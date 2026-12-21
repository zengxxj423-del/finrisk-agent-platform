"""LightGBM + Optuna 离线训练、代价敏感阈值寻优与模型元数据/基线分布导出脚本。"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from contracts.credit_features import LEGACY_TO_CANONICAL_COLUMNS, VALID_FEATURES
from services.credit_scoring_service.feature_pipeline import (
    ImputationStats,
    fit_imputation_stats,
    transform_dataframe,
)

if TYPE_CHECKING:
    import optuna

TARGET_COLUMN = "SeriousDlqin2yrs"
DEFAULT_DATA_PATH = Path("data/raw/Bank_Default_CSV/data/cs-training.csv")
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

ImbalanceStrategy = Literal["none", "balanced"]

# 干净、可解释、防过拟合的金融风控 GBDT 标准基线参数
BASELINE_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": ["auc", "average_precision"],
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "max_depth": 6,
    "learning_rate": 0.03,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "deterministic": True,
    "force_col_wise": True,
    "seed": 42,
    "verbosity": -1,
}

# Optuna 搜索空间显式外置，固化进 model_metadata.json 满足 MRM 模型风险审计要求
OPTUNA_SEARCH_SPACE: dict[str, Any] = {
    "num_leaves": [15, 63],
    "max_depth": [4, 10],
    "learning_rate": [0.01, 0.05, "log"],
    "min_child_samples": [30, 150],
    "subsample": [0.65, 0.95],
    "colsample_bytree": [0.60, 0.95],
    "reg_alpha": [1e-4, 10.0, "log"],
    "reg_lambda": [1e-3, 10.0, "log"],
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_clean_raw_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    加载原始信贷训练集并执行确定性行级清洗 (严格对齐 RawCreditFeatures 契约边界):
    - 剔除缺失或非法目标标签行
    - 剔除 age < 18 或 age > 120 脏样本 (拦截 cs-training.csv 中的 age == 0 异常行)
    - 剔除必填非空数值列为 NaN 或负数的脏记录
    特征填充与 16 维衍生统一交由 feature_pipeline.py 执行。严禁在此写 ad-hoc 逻辑
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到原始训练集 CSV:{csv_path}")

    df = pd.read_csv(csv_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"训练集缺少目标列 '{TARGET_COLUMN}'")

    df = df.rename(columns=LEGACY_TO_CANONICAL_COLUMNS)
    expected_raw = set(LEGACY_TO_CANONICAL_COLUMNS.values())
    missing_cols = expected_raw - set(df.columns)
    if missing_cols:
        raise ValueError(f"训练集缺少原始特征列:{sorted(missing_cols)}")

    raw_rows = len(df)
    valid_target = df[TARGET_COLUMN].isin([0, 1])
    valid_age = df["age"].between(18, 120, inclusive="both")

    non_null_non_neg_cols = (
        "revolving_utilization",
        "past_due_30_59_days",
        "debt_ratio",
        "open_credit_lines",
        "past_due_90_plus_days",
        "real_estate_loans",
        "past_due_60_89_days",
    )
    valid_core = pd.Series(True, index=df.index)
    for col in non_null_non_neg_cols:
        valid_core &= df[col].notna() & (df[col] >= 0)

    valid_nullable = (df["monthly_income"].isna() | (df["monthly_income"] >= 0)) & (
        df["num_dependents"].isna()
        | df["num_dependents"].between(0, 30, inclusive="both")
    )

    clean_mask = valid_target & valid_age & valid_core & valid_nullable
    cleaned = df.loc[clean_mask].reset_index(drop=True)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    cleaning_audit = {
        "raw_row_count": int(raw_rows),
        "cleaned_row_count": int(len(cleaned)),
        "dropped_dirty_rows": int(raw_rows - len(cleaned)),
    }
    return cleaned, cleaning_audit


def resolve_scale_pos_weight(
    y_train: np.ndarray,
    strategy: ImbalanceStrategy,
) -> float:
    """
    严格仅基于训练集标签类别权重 (严禁接触 Val/Test，严禁硬编码魔数):
    - 'none'(默认推荐): 保持 scale_pos_weight=1.0,
        输出天然贴近真实经验违约概率(校准 PD),
        再由验证集 precision_recall_curve 锁定 80% 坏账召回动态阈值
    - 'balanced': 按训练集真实负正样本比动态计算，用于对照实验
    """
    if strategy == "none":
        return 1.0

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    if n_pos == 0:
        raise ValueError("训练集正样本数为 0，无法计算 balanced 类别权重")
    return round(float(n_neg / n_pos), 4)


def select_threshold_for_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.80,
) -> tuple[float, float, float]:
    """
    严格在验证集上通过 precision_recall_curve 锁定满足 target_recall 的最高决策阈值，
    在达到坏账拦截底线的前提下最大化查准率、压降误拒优质课群成本
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0, 0.0

    valid_indices = np.flatnonzero(recalls[:-1] >= target_recall)
    best_idx = int(valid_indices[-1]) if len(valid_indices) > 0 else 0

    return (
        float(thresholds[best_idx]),
        float(recalls[best_idx]),
        float(precisions[best_idx]),
    )


def evaluate_binary_risk_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """计算金融信贷风控核心离线指标(含区分度、捕获度与 Brier 校准度)"""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)

    roc_auc = float(roc_auc_score(y_arr, p_arr))
    pr_auc = float(average_precision_score(y_arr, p_arr))
    brier = float(brier_score_loss(y_arr, p_arr))
    fpr, tpr, _ = roc_curve(y_arr, p_arr)
    ks_stat = float(np.max(tpr - fpr))

    order = np.argsort(-p_arr, kind="mergesort")
    y_sorted = y_arr[order]
    top_10_k = max(1, int(round(len(y_sorted) * 0.10)))
    base_bad_rate = float(np.mean(y_sorted))
    total_bads = int(np.sum(y_sorted))

    top_10_bad_rate = float(np.mean(y_sorted[:top_10_k]))
    top_10_lift = float(top_10_bad_rate / base_bad_rate) if base_bad_rate > 0 else 0.0
    top_10_capture = (
        float(np.sum(y_sorted[:top_10_k]) / total_bads) if total_bads > 0 else 0.0
    )

    y_pred = (p_arr >= threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_arr == 1)))
    fp = int(np.sum((y_pred == 1) & (y_arr == 0)))
    fn = int(np.sum((y_pred == 0) & (y_arr == 1)))

    recall_at_th = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    precision_at_th = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    flag_rate_at_th = float(np.mean(y_pred))

    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "ks": round(ks_stat, 6),
        "brier_score": round(brier, 6),
        "top_10_pct_lift": round(top_10_lift, 4),
        "top_10_pct_bad_capture": round(top_10_capture, 6),
        "base_default_rate": round(base_bad_rate, 6),
        "recall_at_threshold": round(recall_at_th, 6),
        "precision_at_threshold": round(precision_at_th, 6),
        "flagged_high_risk_rate": round(flag_rate_at_th, 6),
    }


def compute_quantile_bins_baseline(
    values: np.ndarray,
    n_bins: int = 10,
) -> dict[str, list[float]]:
    """
    计算用于 W11-W12 PSI / CSI 漂移监控的分箱基线
    仅保存有限内部分位边(interior_edges)，确保严格 RFC-8259 JSON 兼容(无 +/-Infinity)
    """
    arr = np.asarray(values, dtype=float)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    raw_edges = np.quantile(arr, quantiles)
    interior_edges = [float(x) for x in np.unique(raw_edges[1:-1])]

    full_edges = np.concatenate(([-np.inf], interior_edges, [np.inf]))
    counts, _ = np.histogram(arr, bins=full_edges)
    total = max(int(np.sum(counts)), 1)
    expected_ratios = [round(float(c / total), 6) for c in counts]

    return {
        "interior_edges": [round(e, 6) for e in interior_edges],
        "expected_ratios": expected_ratios,
    }


def run_optuna_tuning(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    base_params: dict[str, Any],
    n_trials: int,
    num_boost_round: int,
    early_stopping_rounds: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    在当前 16 维特征新流水线上执行干净、可审计的 Optuna 贝叶斯寻优:
    - 优化目标严格锁定为 PR-AUC (针对极度不平衡信贷违约场景)
    - 绝不触碰 Blind Test
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dataset_params = {"feature_pre_filter": False}
    train_set = lgb.Dataset(
        x_train,
        label=y_train,
        feature_name=list(VALID_FEATURES),
        free_raw_data=False,
        params=dataset_params,
    )
    val_set = lgb.Dataset(
        x_val,
        label=y_val,
        reference=train_set,
        feature_name=list(VALID_FEATURES),
        free_raw_data=False,
        params=dataset_params,
    )

    def objective(trial: optuna.Trial) -> float:
        params = dict(base_params)
        params.update(
            {
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.05, log=True
                ),
                "min_child_samples": trial.suggest_int("min_child_samples", 30, 150),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "feature_pre_filter": False,
            }
        )
        booster = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=num_boost_round,
            valid_sets=[val_set],
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)
            ],
        )
        best_iter = (
            booster.best_iteration if booster.best_iteration > 0 else num_boost_round
        )
        preds = np.asarray(booster.predict(x_val, num_iteration=best_iter), dtype=float)
        return float(average_precision_score(y_val, preds))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    tuned = dict(base_params)
    tuned.update(study.best_params)
    tuning_audit = {
        "enabled": True,
        "objective_metric": "validation_pr_auc",
        "n_trials": int(n_trials),
        "best_val_pr_auc": round(float(study.best_value), 6),
        "search_space": OPTUNA_SEARCH_SPACE,
    }
    return tuned, tuning_audit


def train_and_export(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    model_version: str = "lgbm-16feat-v0.1.0",
    target_recall: float = 0.80,
    delinquency_cap: int = 20,
    imbalance_strategy: ImbalanceStrategy = "none",
    num_boost_round: int = 2000,
    early_stopping_rounds: int = 100,
    seed: int = 42,
    enable_optuna: bool = False,
    optuna_trials: int = 30,
) -> dict[str, Any]:
    """
    执行端到端确定性训练，导出纯文本 lgbm_model.txt 与可审计 model_metadata.json
    完全独立于旧 .pkl，训练与推理 100% 共享 feature_pipeline.py
    """
    cleaned_df, cleaning_audit = load_and_clean_raw_dataset(data_path)
    y_all = cleaned_df[TARGET_COLUMN].to_numpy(dtype=int)

    # 严格三层分层切分: 60% Train / 20% Val / 20% Blind Test (防止早停与阈值泄漏)
    train_val_df, test_df = train_test_split(
        cleaned_df,
        test_size=0.20,
        stratify=y_all,
        random_state=seed,
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.25,  # 0.80 * 0.25 = 0.20
        stratify=train_val_df[TARGET_COLUMN].to_numpy(dtype=int),
        random_state=seed,
    )

    # 缺失值统计量仅在 Train 拟合
    imputation_stats: ImputationStats = fit_imputation_stats(
        train_df, delinquency_cap=delinquency_cap
    )

    x_train = transform_dataframe(train_df, imputation_stats, VALID_FEATURES)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)

    x_val = transform_dataframe(val_df, imputation_stats, VALID_FEATURES)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=int)

    x_test = transform_dataframe(test_df, imputation_stats, VALID_FEATURES)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    scale_pos_weight = resolve_scale_pos_weight(y_train, imbalance_strategy)
    lgb_params: dict[str, Any] = {
        **BASELINE_LGBM_PARAMS,
        "scale_pos_weight": scale_pos_weight,
        "seed": seed,
    }

    tuning_audit: dict[str, Any] = {
        "enabled": False,
        "source": "baseline_anti_overfit_defaults",
    }
    if enable_optuna:
        lgb_params, tuning_audit = run_optuna_tuning(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            base_params=lgb_params,
            n_trials=optuna_trials,
            num_boost_round=num_boost_round,
            early_stopping_rounds=early_stopping_rounds,
            seed=seed,
        )

    train_dataset = lgb.Dataset(
        x_train, label=y_train, feature_name=list(VALID_FEATURES)
    )
    val_dataset = lgb.Dataset(
        x_val, label=y_val, reference=train_dataset, feature_name=list(VALID_FEATURES)
    )

    booster = lgb.train(
        params=lgb_params,
        train_set=train_dataset,
        num_boost_round=num_boost_round,
        valid_sets=[val_dataset],
        callbacks=[
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)
        ],
    )
    best_iter = (
        booster.best_iteration if booster.best_iteration > 0 else num_boost_round
    )

    val_prob = np.asarray(booster.predict(x_val, num_iteration=best_iter), dtype=float)
    test_prob = np.asarray(
        booster.predict(x_test, num_iteration=best_iter), dtype=float
    )

    # 动态阈值严格在 Val 集锁定，Blind Test 仅执行只读盲测验收
    threshold_used, val_recall_target, val_precision_target = (
        select_threshold_for_recall(
            y_true=y_val,
            y_prob=val_prob,
            target_recall=target_recall,
        )
    )

    val_metrics = evaluate_binary_risk_metrics(y_val, val_prob, threshold_used)
    test_metrics = evaluate_binary_risk_metrics(y_test, test_prob, threshold_used)

    # 固化 W11-W12 PSI/CSI 监控基线 (特征 CSI 基于训练集，分数 PSI 基于样本外验证集)
    feature_csi_bins = {
        col: compute_quantile_bins_baseline(x_train[col].to_numpy(dtype=float))
        for col in VALID_FEATURES
    }
    score_psi_bins = compute_quantile_bins_baseline(val_prob)

    # 仅导出纯文本 LightGBM 原生模型产物 (零 pickle/joblib 反序列化攻击面)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact_filename = "lgbm_model.txt"
    model_path = artifacts_dir / artifact_filename
    booster.save_model(str(model_path), num_iteration=best_iter)
    artifact_sha256 = _sha256_file(model_path)

    metadata: dict[str, Any] = {
        "model_version": model_version,
        "artifact_filename": artifact_filename,
        "artifact_sha256": artifact_sha256,
        "threshold_used": round(threshold_used, 6),
        "feature_order": list(VALID_FEATURES),
        "imputation_stats": asdict(imputation_stats),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "data_lineage": {
            "source_filename": data_path.name,
            "source_sha256": _sha256_file(data_path),
            **cleaning_audit,
        },
        "split_protocol": {
            "method": "stratified_60_20_20_no_timestamp_in_source",
            "seed": seed,
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "blind_test_rows": int(len(test_df)),
        },
        "training_params": {
            **lgb_params,
            "best_iteration": int(best_iter),
        },
        "tuning_audit": tuning_audit,
        "probability_calibration": {
            "imbalance_strategy": imbalance_strategy,
            "scale_pos_weight": scale_pos_weight,
            "status": (
                "native_binary_logloss_pd"
                if imbalance_strategy == "none"
                else "reweighted_uncalibrated_score"
            ),
            "target_bad_debt_recall": float(target_recall),
            "val_threshold_recall": round(val_recall_target, 6),
            "val_threshold_precision": round(val_precision_target, 6),
        },
        "offline_metrics": {
            "validation": val_metrics,
            "blind_test_eval_01": test_metrics,
        },
        "baseline_distributions": {
            "feature_csi_bins": feature_csi_bins,
            "score_psi_bins": score_psi_bins,
        },
    }

    meta_path = artifacts_dir / "model_metadata.json"
    meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return metadata


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练确定性 16 特征 LightGBM 违约预测模型 "
        "(支持干净基线与 -- tune Optuna)"
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--model-version", type=str, default="lgbm-16feat-v0.1.0")
    parser.add_argument("--target-recall", type=float, default=0.80)
    parser.add_argument("--delinquency-cap", type=int, default=20)
    parser.add_argument(
        "--imbalance-strategy",
        type=str,
        choices=("none", "balanced"),
        default="none",
        help="none=保持原始样本先验以保留真实 PD 校准度(默认); "
        "balanced=按训练集负正比动态加权",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tune",
        action="store_true",
        help="在当前 16 特征新流水线与纯净 Val 集上运行 Optuna 贝叶斯寻优",
    )
    parser.add_argument("--n-trials", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    meta = train_and_export(
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        model_version=args.model_version,
        target_recall=args.target_recall,
        delinquency_cap=args.delinquency_cap,
        imbalance_strategy=args.imbalance_strategy,
        seed=args.seed,
        enable_optuna=args.tune,
        optuna_trials=args.n_trials,
    )

    test_m = meta["offline_metrics"]["blind_test_eval_01"]
    val_m = meta["offline_metrics"]["validation"]
    cal = meta["probability_calibration"]
    print("=" * 74)
    print(
        f"模型版本      : {meta['model_version']}"
        f"(Optuna={meta['tuning_audit']['enabled']})"
    )
    print(f"产物路径      : {args.artifacts_dir / meta['artifact_filename']}")
    print(f"模型 SHA-256  : {meta['artifact_sha256']}")
    print(f"最优迭代轮数  : {meta['training_params']['best_iteration']}")
    print(
        f"概率校准口径  : {cal['status']} (scale_pos_weight={cal['scale_pos_weight']})"
    )
    print(f"清洗剔除脏行  : {meta['data_lineage']['dropped_dirty_rows']} 行")
    print(f"训练期填充统计: {meta['imputation_stats']}")
    print(
        f"锁定动态阈值  : {meta['threshold_used']} "
        f"(Val 召回率={val_m['recall_at_threshold']:.4f})"
    )
    print("-" * 74)
    print("【可直接回填台账 EVAL-01 的 Blind Test 真实离线指标】")
    print(f"  ROC-AUC                : {test_m['roc_auc']:.4f}")
    print(f"  PR-AUC                 : {test_m['pr_auc']:.4f}")
    print(f"  KS                     : {test_m['ks']:.4f}")
    print(f"  Brier Score (校准误差) : {test_m['brier_score']:.4f}")
    print(f"  Top 10% Lift           : {test_m['top_10_pct_lift']:.2f}x")
    print(f"  Top 10% 违约捕获率     : {test_m['top_10_pct_bad_capture']:.4%}")
    print(f"  阈值处盲测坏账召回率   : {test_m['recall_at_threshold']:.4%}")
    print(f"  阈值处盲测查准率       : {test_m['precision_at_threshold']:.4%}")
    print(f"  阈值处高风险标记率     : {test_m['flagged_high_risk_rate']:.4%}")
    print("=" * 74)


if __name__ == "__main__":
    main()
