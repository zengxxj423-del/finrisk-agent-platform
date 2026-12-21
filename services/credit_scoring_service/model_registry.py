"""模型产物、版本元数据、特征 Schema 与代价敏感决策阈值加载注册表。"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from numpy.typing import NDArray

from contracts.credit_features import VALID_FEATURES
from contracts.scoring import ScoreRequest, ScoreResponse, ShapFactor
from services.credit_scoring_service.feature_pipeline import (
    ImputationStats,
    transform_raw_to_16_features,
)


@dataclass(frozen=True)
class ModelMetadata:
    model_version: str
    artifact_filename: str
    artifact_sha256: str
    threshold_used: float
    feature_order: tuple[str, ...]
    imputation_stats: ImputationStats


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_positive_shap_row(raw_shap: Any) -> NDArray[np.float64]:
    """兼容不同版本 SHAP（list[neg, pos]、3D ndarray 或 2D ndarray）。"""
    arr: NDArray[np.float64] = (
        np.asarray(raw_shap[-1], dtype=np.float64)
        if isinstance(raw_shap, list)
        else np.asarray(raw_shap, dtype=np.float64)
    )
    if arr.ndim == 3:
        return np.asarray(arr[0, :, -1], dtype=np.float64)
    if arr.ndim == 2:
        return np.asarray(arr[0], dtype=np.float64)
    return np.asarray(arr.ravel(), dtype=np.float64)


class CreditScoringEngine:
    """确定性 LightGBM 违约预测与 SHAP 归因引擎 (单例预热，支持依赖注入测试)"""

    def __init__(self, booster: lgb.Booster, metadata: ModelMetadata) -> None:
        if tuple(metadata.feature_order) != VALID_FEATURES:
            raise ValueError("模型特征顺序与全局 VALID_FEATURES 契约不一致，拒绝上线")
        self.booster = booster
        self.metadata = metadata
        self.explainer = shap.TreeExplainer(self.booster)

    @classmethod
    def from_artifacts_dir(cls, artifacts_dir: Path) -> CreditScoringEngine:
        meta_path = artifacts_dir / "model_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"未找到模型元数据 {meta_path}，请先运行 "
                "training/train_lgbm.py 生成可复现产物"
            )
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model_path = artifacts_dir / raw_meta["artifact_filename"]
        if not model_path.exists():
            raise FileNotFoundError(f"未找到 LightGBM 模型文件: {model_path}")

        observed_sha256 = _sha256_file(model_path)
        expected_sha256 = raw_meta["artifact_sha256"]
        if observed_sha256 != expected_sha256:
            raise RuntimeError(
                f"模型产物 SHA-256 校验失败:"
                f"期望 {expected_sha256}, 实测 {observed_sha256}"
                f"({model_path})，疑似产物被篡改或版本漂移"
            )

        stats_raw = raw_meta["imputation_stats"]
        metadata = ModelMetadata(
            model_version=str(raw_meta["model_version"]),
            artifact_filename=str(raw_meta["artifact_filename"]),
            artifact_sha256=observed_sha256,
            threshold_used=float(raw_meta["threshold_used"]),
            feature_order=tuple(raw_meta["feature_order"]),
            imputation_stats=ImputationStats(
                monthly_income_median=float(stats_raw["monthly_income_median"]),
                num_dependents_median=float(stats_raw["num_dependents_median"]),
                delinquency_cap=int(stats_raw.get("delinquency_cap", 20)),
            ),
        )
        booster = lgb.Booster(model_file=str(model_path))
        return cls(booster=booster, metadata=metadata)

    def score(self, request: ScoreRequest) -> ScoreResponse:
        start = time.perf_counter()
        derived = transform_raw_to_16_features(
            request.features, self.metadata.imputation_stats
        )
        ordered_values = derived.to_ordered_list(self.metadata.feature_order)
        x_df = pd.DataFrame([ordered_values], columns=list(self.metadata.feature_order))

        raw_pred = float(np.asarray(self.booster.predict(x_df)).ravel()[0])
        pd_score = float(np.clip(raw_pred, 0.0, 1.0))

        shap_row = _extract_positive_shap_row(self.explainer.shap_values(x_df))
        indexed = sorted(
            zip(self.metadata.feature_order, ordered_values, shap_row, strict=True),
            key=lambda item: abs(float(item[2])),
            reverse=True,
        )[: request.top_k_shap]

        shap_factors = [
            ShapFactor(
                feature_name=name,
                feature_value=float(val),
                shap_value=float(sv),
                direction="increases_risk" if float(sv) >= 0 else "decreases_risk",
            )
            for name, val, sv in indexed
        ]

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return ScoreResponse(
            case_id=request.case_id,
            trace_id=request.trace_id,
            model_version=self.metadata.model_version,
            artifact_sha256=self.metadata.artifact_sha256,
            threshold_used=self.metadata.threshold_used,
            pd_score=pd_score,
            model_high_risk_flag=pd_score >= self.metadata.threshold_used,
            derived_features=derived,
            shap_top_factors=shap_factors,
            latency_ms=elapsed_ms,
        )
