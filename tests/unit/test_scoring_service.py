"""资产 A 违约打分微服务 API、SHAP 归因与异常处理单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from contracts.credit_features import VALID_FEATURES, RawCreditFeatures
from contracts.rules import RuleAtom
from services.credit_scoring_service.app import create_app
from services.credit_scoring_service.artifact_io import resolve_artifacts_dir
from services.credit_scoring_service.feature_pipeline import (
    ImputationStats,
    transform_dataframe,
    transform_raw_to_16_features,
)
from services.credit_scoring_service.model_registry import (
    CreditScoringEngine,
    ModelMetadata,
)


def _sample_raw_payload(override: dict[str, object] | None = None) -> dict[str, object]:
    now = datetime(2026, 12, 21, 10, 0, tzinfo=UTC)
    payload: dict[str, object] = {
        "decision_time": now.isoformat(),
        "feature_snapshot_time": (now - timedelta(hours=1)).isoformat(),
        "RevolvingUtilizationOfUnsecuredLines": 0.45,
        "age": 36,
        "NumberOfTime30-59DaysPastDueNotWorse": 1,
        "DebtRatio": 0.35,
        "MonthlyIncome": 12000.0,
        "NumberOfOpenCreditLinesAndLoans": 6,
        "NumberOfTimes90DaysLate": 1,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 2,
    }
    if override:
        payload.update(override)
    return payload


@pytest.fixture(scope="module")
def scoring_client() -> TestClient:
    rng = np.random.default_rng(42)
    n = 120
    raw_df = pd.DataFrame(
        {
            "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0.0, 1.2, n),
            "age": rng.integers(22, 70, n),
            "NumberOfTime30-59DaysPastDueNotWorse": rng.integers(0, 4, n),
            "DebtRatio": rng.uniform(0.05, 1.5, n),
            "MonthlyIncome": rng.uniform(3000, 25000, n),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 15, n),
            "NumberOfTimes90DaysLate": rng.integers(0, 3, n),
            "NumberRealEstateLoansOrLines": rng.integers(0, 4, n),
            "NumberOfTime60-89DaysPastDueNotWorse": rng.integers(0, 3, n),
            "NumberOfDependents": rng.integers(0, 5, n),
        }
    )
    stats = ImputationStats(monthly_income_median=8000.0, num_dependents_median=1.0)
    x_train = transform_dataframe(raw_df, stats)
    y_train = (
        (x_train["weighted_delinquency_score"] >= 9) | (x_train["debt_ratio"] > 0.9)
    ).astype(int)

    dataset = lgb.Dataset(x_train, label=y_train)
    booster = lgb.train(
        {"objective": "binary", "verbosity": -1, "num_leaves": 7, "seed": 42},
        dataset,
        num_boost_round=15,
    )
    metadata = ModelMetadata(
        model_version="lgbm-unit-test-v0.1",
        artifact_filename="in_memory_test.txt",
        artifact_sha256="0" * 64,
        threshold_used=0.3142,
        feature_order=VALID_FEATURES,
        imputation_stats=stats,
    )
    engine = CreditScoringEngine(booster=booster, metadata=metadata)
    with TestClient(create_app(engine=engine)) as client:
        yield client


def test_extra_forbid_blocks_unauthorized_fields() -> None:
    payload = _sample_raw_payload({"bypass_redline": True})
    with pytest.raises(ValidationError):
        RawCreditFeatures.model_validate(payload)


def test_time_travel_leakage_is_blocked() -> None:
    now = datetime(2026, 12, 21, 10, 0, tzinfo=UTC)
    payload = _sample_raw_payload(
        {
            "decision_time": now.isoformat(),
            "feature_snapshot_time": (now + timedelta(minutes=5)).isoformat(),
        }
    )
    with pytest.raises(ValidationError, match="时间穿越"):
        RawCreditFeatures.model_validate(payload)


def test_rule_atom_rejects_hallucinated_feature_name() -> None:
    with pytest.raises(ValidationError, match="VALID_FEATURES"):
        RuleAtom(feature_name="non_existent_magic_score", operator=">", threshold=0.5)


def test_training_and_serving_feature_derivation_parity() -> None:
    stats = ImputationStats(monthly_income_median=6000.0, num_dependents_median=0.0)
    # 同时覆盖缺失月收入、0 家属防除零、98 哨兵值截断
    payload = _sample_raw_payload(
        {
            "MonthlyIncome": None,
            "NumberOfDependents": 0,
            "NumberOfTime30-59DaysPastDueNotWorse": 98,
            "NumberOfTime60-89DaysPastDueNotWorse": 0,
            "NumberOfTimes90DaysLate": 0,
        }
    )
    raw = RawCreditFeatures.model_validate(payload)
    online_vec = transform_raw_to_16_features(raw, stats)

    df_row = pd.DataFrame(
        [
            {
                "RevolvingUtilizationOfUnsecuredLines": payload[
                    "RevolvingUtilizationOfUnsecuredLines"
                ],
                "age": payload["age"],
                "NumberOfTime30-59DaysPastDueNotWorse": 98,
                "DebtRatio": payload["DebtRatio"],
                "MonthlyIncome": np.nan,
                "NumberOfOpenCreditLinesAndLoans": 6,
                "NumberOfTimes90DaysLate": 0,
                "NumberRealEstateLoansOrLines": 1,
                "NumberOfTime60-89DaysPastDueNotWorse": 0,
                "NumberOfDependents": 0,
            }
        ]
    )
    offline_row = transform_dataframe(df_row, stats).iloc[0].to_dict()

    assert online_vec.monthly_income == 6000.0
    assert online_vec.income_per_capita == 6000.0  # 6000 / (0 + 1)
    assert online_vec.past_due_30_59_days == 20.0  # 98 哨兵值被确定性截断
    assert online_vec.max_delinquency_level == 1
    assert online_vec.weighted_delinquency_score == 20.0
    for col in VALID_FEATURES:
        assert getattr(online_vec, col) == pytest.approx(offline_row[col], abs=1e-9)


def test_fastapi_score_endpoint_returns_pd_and_shap(scoring_client: TestClient) -> None:
    health_resp = scoring_client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is True
    assert health_resp.json()["feature_count"] == 16

    req_body = {
        "case_id": "CASE-20261221-001",
        "trace_id": "trace-abc12345",
        "features": _sample_raw_payload(),
        "top_k_shap": 5,
    }
    resp = scoring_client.post("/v1/score", json=req_body)
    assert resp.status_code == 200
    assert resp.headers["X-Trace-Id"] == "trace-abc12345"
    data = resp.json()
    assert 0.0 <= data["pd_score"] <= 1.0
    assert data["threshold_used"] == pytest.approx(0.3142)
    assert len(data["shap_top_factors"]) == 5
    assert (
        data["derived_features"]["weighted_delinquency_score"] == 10.0
    )  # 1*1 + 3*0 + 9*1
    assert data["derived_features"]["max_delinquency_level"] == 3


def test_resolve_artifacts_dir_supports_versioned_subdir(tmp_path: Path) -> None:
    """验证产物路径解析兼容根目录直放与按语义版本子目录归档两种布局。"""
    versioned = tmp_path / "v0.1.0"
    versioned.mkdir()
    (versioned / "model_metadata.json").write_text("{}", encoding="utf-8")

    assert resolve_artifacts_dir(tmp_path, "v0.1.0") == versioned
    with pytest.raises(FileNotFoundError):
        resolve_artifacts_dir(tmp_path, "v9.9.9")
