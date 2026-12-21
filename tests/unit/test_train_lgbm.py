from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from contracts.credit_features import VALID_FEATURES
from services.credit_scoring_service.app import create_app
from services.credit_scoring_service.model_registry import CreditScoringEngine
from services.credit_scoring_service.training.train_lgbm import (
    compute_quantile_bins_baseline,
    train_and_export,
)


def _build_synthetic_credit_csv(csv_path: Path, n: int = 300, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    d30 = rng.integers(0, 3, n)
    d60 = rng.integers(0, 2, n)
    d90 = rng.integers(0, 2, n)
    debt_ratio = rng.uniform(0.05, 1.4, n)
    target = ((d90 >= 1) | ((d30 + d60 >= 2) & (debt_ratio > 0.7))).astype(int)

    df = pd.DataFrame(
        {
            "Unnamed: 0": np.arange(1, n + 1),
            "SeriousDlqin2yrs": target,
            "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0.0, 1.1, n),
            "age": rng.integers(22, 68, n),
            "NumberOfTime30-59DaysPastDueNotWorse": d30,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": np.where(
                rng.random(n) < 0.15, np.nan, rng.uniform(3500, 20000, n)
            ),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 14, n),
            "NumberOfTimes90DaysLate": d90,
            "NumberRealEstateLoansOrLines": rng.integers(0, 3, n),
            "NumberOfTime60-89DaysPastDueNotWorse": d60,
            "NumberOfDependents": np.where(
                rng.random(n) < 0.05, np.nan, rng.integers(0, 4, n)
            ),
        }
    )
    # 注入经典 age == 0 脏样本，验证清洗门禁
    df.loc[0, "age"] = 0
    df.to_csv(csv_path, index=False)


def test_baseline_train_export_and_reload_into_scoring_engine(tmp_path: Path) -> None:
    csv_path = tmp_path / "cs-training.csv"
    artifacts_dir = tmp_path / "artifacts"
    _build_synthetic_credit_csv(csv_path)

    meta = train_and_export(
        data_path=csv_path,
        artifacts_dir=artifacts_dir,
        model_version="lgbm-baseline-v0.1",
        imbalance_strategy="none",
        num_boost_round=40,
        early_stopping_rounds=10,
    )

    assert meta["data_lineage"]["dropped_dirty_rows"] == 1
    assert meta["tuning_audit"]["enabled"] is False
    assert meta["probability_calibration"]["status"] == "native_binary_logloss_pd"
    assert meta["probability_calibration"]["scale_pos_weight"] == 1.0
    assert "brier_score" in meta["offline_metrics"]["blind_test_eval_01"]
    assert set(meta["baseline_distributions"]["feature_csi_bins"].keys()) == set(
        VALID_FEATURES
    )
    # 断言所有 CSI 与 PSI 基线桶占比严格 > 0，杜绝零占比空桶导致漂移公式失明
    for col, spec in meta["baseline_distributions"]["feature_csi_bins"].items():
        assert all(ratio > 0.0 for ratio in spec["expected_ratios"]), (
            f"特征 {col} 存在空基线桶: {spec}"
        )
    assert all(
        ratio > 0.0
        for ratio in meta["baseline_distributions"]["score_psi_bins"]["expected_ratios"]
    )

    loaded_meta = json.loads(
        (artifacts_dir / "model_metadata.json").read_text(encoding="utf-8")
    )
    assert loaded_meta["artifact_sha256"] == meta["artifact_sha256"]

    engine = CreditScoringEngine.from_artifacts_dir(artifacts_dir)
    now = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
    with TestClient(create_app(engine=engine)) as client:
        resp = client.post(
            "/v1/score",
            json={
                "case_id": "CASE-TRAIN-SMOKE-001",
                "trace_id": "trace-smoke-998877",
                "features": {
                    "decision_time": now.isoformat(),
                    "feature_snapshot_time": (now - timedelta(minutes=30)).isoformat(),
                    "RevolvingUtilizationOfUnsecuredLines": 0.62,
                    "age": 41,
                    "NumberOfTime30-59DaysPastDueNotWorse": 1,
                    "DebtRatio": 0.48,
                    "MonthlyIncome": None,
                    "NumberOfOpenCreditLinesAndLoans": 7,
                    "NumberOfTimes90DaysLate": 0,
                    "NumberRealEstateLoansOrLines": 1,
                    "NumberOfTime60-89DaysPastDueNotWorse": 0,
                    "NumberOfDependents": 2,
                },
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "lgbm-baseline-v0.1"
    assert body["artifact_sha256"] == meta["artifact_sha256"]
    assert 0.0 <= body["pd_score"] <= 1.0
    assert len(body["shap_top_factors"]) == 5


def test_optuna_tuning_and_balanced_strategy_lineage(tmp_path: Path) -> None:
    csv_path = tmp_path / "cs-training.csv"
    artifacts_dir = tmp_path / "artifacts_tuned"
    _build_synthetic_credit_csv(csv_path, n=320, seed=11)

    meta = train_and_export(
        data_path=csv_path,
        artifacts_dir=artifacts_dir,
        model_version="lgbm-challenger-v0.1.1",
        imbalance_strategy="balanced",
        num_boost_round=25,
        early_stopping_rounds=8,
        enable_optuna=True,
        optuna_trials=2,
    )

    assert meta["tuning_audit"]["enabled"] is True
    assert meta["tuning_audit"]["n_trials"] == 2
    assert meta["probability_calibration"]["status"] == "reweighted_uncalibrated_score"
    assert meta["probability_calibration"]["scale_pos_weight"] > 0.0
    assert (artifacts_dir / "lgbm_model.txt").exists()


def test_zero_inflated_csi_bins_have_no_empty_buckets() -> None:
    """验证 95% 零值的稀疏逾期特征与连续占比特征均能拆出有效非空基线桶。"""
    sparse_counts = np.array([0] * 950 + [1] * 35 + [2] * 10 + [3] * 5, dtype=float)
    count_bins = compute_quantile_bins_baseline(sparse_counts)
    assert len(count_bins["interior_edges"]) >= 2
    assert count_bins["interior_edges"][0] == 0.5
    assert all(r > 0.0 for r in count_bins["expected_ratios"])
    assert sum(count_bins["expected_ratios"]) == pytest.approx(1.0, abs=1e-4)

    sparse_ratios = np.array(
        [0.0] * 940 + [0.25] * 10 + [0.5] * 20 + [1.0] * 30, dtype=float
    )
    ratio_bins = compute_quantile_bins_baseline(sparse_ratios)
    assert len(ratio_bins["interior_edges"]) >= 2
    assert all(r > 0.0 for r in ratio_bins["expected_ratios"])
    assert sum(ratio_bins["expected_ratios"]) == pytest.approx(1.0, abs=1e-4)
