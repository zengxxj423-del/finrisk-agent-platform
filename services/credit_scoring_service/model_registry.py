"""模型产物、版本元数据、特征 Schema 与代价敏感决策阈值加载注册表。"""

from __future__ import annotations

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
from services.credit_scoring_service.artifact_io import (
    METADATA_FILENAME,
    compute_file_sha256,
)
from services.credit_scoring_service.feature_pipeline import (
    ImputationStats,
    transform_raw_to_16_features,
)

DEFAULT_DELINQUENCY_CAP = 20  # 逾期次数默认截断上限


@dataclass(frozen=True)
class ModelMetadata:
    """
    功能说明：不可变模型元数据对象，固化模型版本、产物摘要、最优阈值、
    特征列顺序及训练集拟合的缺失值填充统计量。
    """

    model_version: str
    artifact_filename: str
    artifact_sha256: str
    threshold_used: float
    feature_order: tuple[str, ...]
    imputation_stats: ImputationStats


def _extract_positive_shap_row(raw_shap: Any) -> NDArray[np.float64]:
    """
    功能说明：兼容多版本 SHAP 输出形态（list[neg, pos]、3D 或 2D ndarray），
    统一提取单笔样本的正类违约风险贡献向量。

    参数：
        raw_shap (Any): TreeExplainer.shap_values 的原始返回值。

    返回：
        NDArray[np.float64]: 长度为特征数的一维正类 SHAP 向量。
    """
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
    """
    功能说明：确定性 LightGBM 违约预测与 SHAP 局部归因引擎。
    采用服务启动期单例预热，同时支持依赖注入以实现无磁盘副作用的单元测试。
    """

    def __init__(self, booster: lgb.Booster, metadata: ModelMetadata) -> None:
        """
        功能说明：初始化推理引擎并校验特征列顺序与全局契约一致。

        参数：
            booster (lgb.Booster): 已加载的 LightGBM 树模型实例。
            metadata (ModelMetadata): 对应的模型元数据与填充统计量。

        异常：
            ValueError: 模型特征顺序与 VALID_FEATURES 不一致时拒绝上线。
        """
        if tuple(metadata.feature_order) != VALID_FEATURES:
            raise ValueError("模型特征顺序与全局 VALID_FEATURES 契约不一致，拒绝上线")
        self.booster = booster
        self.metadata = metadata
        self.explainer = shap.TreeExplainer(self.booster)

    @classmethod
    def from_artifacts_dir(cls, artifacts_dir: Path) -> CreditScoringEngine:
        """
        功能说明：从指定产物目录读取元数据、校验模型文件存在性与 SHA-256 完整性，
        验签通过后加载纯文本 LightGBM 模型并构造推理引擎。

        参数：
            artifacts_dir (Path): 包含 model_metadata.json 与模型文件的目录。

        返回：
            CreditScoringEngine: 验签并预热完成的确定性推理引擎。

        异常：
            FileNotFoundError: 元数据文件或模型文件缺失时抛出。
            RuntimeError: 模型文件 SHA-256 与元数据不匹配（疑似篡改/漂移）时抛出。
            ValueError: 特征顺序与全系统契约不一致时抛出。
        """
        meta_path = artifacts_dir / METADATA_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(
                f"未找到模型元数据 {meta_path}，请先运行 "
                "training/train_lgbm.py 生成可复现产物"
            )
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model_path = artifacts_dir / raw_meta["artifact_filename"]
        if not model_path.exists():
            raise FileNotFoundError(f"未找到 LightGBM 模型文件: {model_path}")

        observed_sha256 = compute_file_sha256(model_path)
        expected_sha256 = raw_meta["artifact_sha256"]
        if observed_sha256 != expected_sha256:
            raise RuntimeError(
                f"模型产物 SHA-256 校验失败: "
                f"期望 {expected_sha256}, 实测 {observed_sha256} "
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
                delinquency_cap=int(
                    stats_raw.get("delinquency_cap", DEFAULT_DELINQUENCY_CAP)
                ),
            ),
        )
        booster = lgb.Booster(model_file=str(model_path))
        return cls(booster=booster, metadata=metadata)

    def score(self, request: ScoreRequest) -> ScoreResponse:
        """
        功能说明：对单笔授信申请执行 16 维特征衍生、确定性违约概率（PD）推理、
        阈值判定及 Top-K SHAP 白盒归因。

        参数：
            request (ScoreRequest): 经 Pydantic 校验的强类型打分请求。

        返回：
            ScoreResponse: 含违约概率、高风险标记、衍生特征与 SHAP 归因的响应对象。
        """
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
