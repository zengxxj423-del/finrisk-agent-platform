"""LightGBM + Optuna 离线训练、代价敏感阈值寻优与模型元数据/基线分布导出脚本。"""

from __future__ import annotations

import argparse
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
from services.credit_scoring_service.artifact_io import (
    METADATA_FILENAME,
    compute_file_sha256,
)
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

ZERO_BIN_EPSILON = 1e-6  # 零膨胀连续特征的零值隔离边界（保留 6 位小数不归零）
INTEGER_HALF_STEP = 0.5  # 离散整数特征半整数分箱偏移，避免左闭右开产生空桶
EDGE_ROUND_DIGITS = 6  # 分箱边界与占比序列化保留小数位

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


def load_and_clean_raw_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    功能说明：加载原始信贷训练集并执行确定性行级清洗（对齐 RawCreditFeatures）：
    - 剔除缺失或非法目标标签行
    - 剔除 age < 18 或 age > 120 脏样本（拦截 cs-training.csv 中的 age == 0 异常行）
    - 剔除必填非空数值列为 NaN 或负数的脏记录
    特征填充与 16 维衍生统一交由 feature_pipeline.py 执行，严禁在此写 ad-hoc 逻辑。

    参数：
        csv_path (Path): 原始训练集 CSV 文件路径。

    返回：
        tuple[pd.DataFrame, dict[str, int]]: 清洗后的 DataFrame 与行级清洗审计统计。

    异常：
        FileNotFoundError: 原始 CSV 文件不存在时抛出。
        ValueError: 缺少目标列或必要原始特征列时抛出。
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到原始训练集 CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"训练集缺少目标列 '{TARGET_COLUMN}'")

    df = df.rename(columns=LEGACY_TO_CANONICAL_COLUMNS)
    expected_raw = set(LEGACY_TO_CANONICAL_COLUMNS.values())
    missing_cols = expected_raw - set(df.columns)
    if missing_cols:
        raise ValueError(f"训练集缺少原始特征列: {sorted(missing_cols)}")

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
    功能说明：严格仅基于训练集标签计算类别权重（严禁接触 Val/Test，严禁硬编码魔数）：
    - 'none'（默认推荐）：保持 scale_pos_weight=1.0，保留真实经验违约概率校准度；
    - 'balanced'：按训练集负正样本比动态计算，用于对照实验。

    参数：
        y_train (np.ndarray): 训练集二分类标签数组。
        strategy (ImbalanceStrategy): 不平衡处理策略。

    返回：
        float: 传递给 LightGBM 的 scale_pos_weight 参数值。

    异常：
        ValueError: balanced 模式下训练集正样本数为 0 时抛出。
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
    功能说明：严格在验证集上通过 precision_recall_curve 锁定满足 target_recall 的
    最高决策阈值，在达到坏账拦截底线的前提下最大化查准率、压降误拒优质客群成本。

    参数：
        y_true (np.ndarray): 验证集真实标签。
        y_prob (np.ndarray): 验证集预测违约概率。
        target_recall (float): 目标坏账召回率底线，默认 0.80。

    返回：
        tuple[float, float, float]: (决策阈值, 对应召回率, 对应查准率)。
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
    """
    功能说明：计算金融信贷风控核心离线指标（含区分度、头部捕获度与 Brier 校准度）。

    参数：
        y_true (np.ndarray): 真实二分类标签。
        y_prob (np.ndarray): 模型预测违约概率。
        threshold (float): 锁定后的二分类高风险判定阈值。

    返回：
        dict[str, float]: 包含 ROC-AUC、PR-AUC、KS、Brier Score 与 Top 10% Lift 的字典。
    """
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


def _build_candidate_bin_edges(arr: np.ndarray, n_bins: int) -> list[float]:
    """
    功能说明：针对零膨胀/离散计数与连续特征分别生成候选分箱内边界，
    避免 np.histogram 左闭右开导致零膨胀逾期特征退化为单一死桶。

    参数：
        arr (np.ndarray): 有限数值特征或分数一维数组。
        n_bins (int): 目标最大分箱数量。

    返回：
        list[float]: 去重、四舍五入并排序后的候选内边界列表。
    """
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    is_non_negative = min_val >= 0.0
    is_integer = bool(np.all(np.isclose(arr, np.round(arr))))
    zero_ratio = float(np.mean(arr == 0.0))

    raw_candidates: list[float] = []

    if is_non_negative and zero_ratio >= (1.0 / max(n_bins, 1)):
        # 零膨胀特征（如 90+ 逾期次数、严重逾期占比）：显式将 0 值隔离到独立首桶
        pos = arr[arr > 0.0]
        if is_integer:
            raw_candidates.append(INTEGER_HALF_STEP)
            if len(pos) > 0:
                unique_pos = np.unique(np.round(pos))
                if len(unique_pos) <= max(n_bins - 1, 1):
                    raw_candidates.extend(
                        float(v) + INTEGER_HALF_STEP for v in unique_pos[:-1]
                    )
                else:
                    q_pos = np.quantile(pos, np.linspace(0.0, 1.0, max(2, n_bins)))[
                        1:-1
                    ]
                    raw_candidates.extend(
                        float(np.floor(q)) + INTEGER_HALF_STEP for q in q_pos
                    )
        else:
            raw_candidates.append(ZERO_BIN_EPSILON)
            if len(pos) > 0:
                pos_min = float(np.min(pos))
                pos_max = float(np.max(pos))
                q_pos = np.quantile(pos, np.linspace(0.0, 1.0, max(2, n_bins)))[1:-1]
                valid_q = [float(q) for q in q_pos if ZERO_BIN_EPSILON < q < pos_max]
                if not valid_q and pos_min < pos_max:
                    # 当正值子集尾部高度集中（如大量等于 1.0）时，用中点保留分布区分度
                    valid_q = [(pos_min + pos_max) / 2.0]
                raw_candidates.extend(valid_q)
    elif is_integer:
        # 普通离散整数特征（如年龄、信贷账户数）：采用半整数边界避开整点粘连
        q_vals = np.quantile(arr, np.linspace(0.0, 1.0, n_bins + 1))[1:-1]
        raw_candidates.extend(float(np.floor(q)) + INTEGER_HALF_STEP for q in q_vals)
    else:
        # 连续特征：标准等频分位数切分
        q_vals = np.quantile(arr, np.linspace(0.0, 1.0, n_bins + 1))[1:-1]
        raw_candidates.extend(float(q) for q in q_vals)

    rounded_edges = sorted(
        {
            round(edge, EDGE_ROUND_DIGITS)
            for edge in raw_candidates
            if min_val < round(edge, EDGE_ROUND_DIGITS) < max_val
        }
    )
    return rounded_edges


def compute_quantile_bins_baseline(
    values: np.ndarray,
    n_bins: int = 10,
) -> dict[str, list[float]]:
    """
    功能说明：计算用于 W11-W12 PSI / CSI 漂移监控的分箱基线。
    - 仅保存有限内部分位边（interior_edges），确保严格 RFC-8259 JSON 兼容；
    - 通过空桶剪枝保证每个有效基线桶的 expected_ratio 严格大于 0，避免 CSI 除零或失明。

    参数：
        values (np.ndarray): 训练集特征列或验证集分数数组。
        n_bins (int): 目标最大分箱数，默认 10。

    返回：
        dict[str, list[float]]: 包含 interior_edges 与 expected_ratios 的基线字典。
    """
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0 or np.isclose(float(np.min(arr)), float(np.max(arr))):
        return {"interior_edges": [], "expected_ratios": [1.0]}

    candidate_edges = _build_candidate_bin_edges(arr, n_bins=n_bins)

    # 贪心空桶剪枝：确保任意相邻边界形成的桶内样本数严格 > 0
    pruned_edges: list[float] = []
    prev_edge = -np.inf
    for edge in candidate_edges:
        left_count = int(np.sum((arr >= prev_edge) & (arr < edge)))
        right_count = int(np.sum(arr >= edge))
        if left_count > 0 and right_count > 0:
            pruned_edges.append(edge)
            prev_edge = edge

    full_edges = np.concatenate(([-np.inf], pruned_edges, [np.inf]))
    counts, _ = np.histogram(arr, bins=full_edges)
    total = max(int(np.sum(counts)), 1)
    expected_ratios = [round(float(c / total), EDGE_ROUND_DIGITS) for c in counts]

    return {
        "interior_edges": pruned_edges,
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
    功能说明：在当前 16 维特征新流水线上执行干净、可审计的 Optuna 贝叶斯寻优：
    - 优化目标严格锁定为验证集 PR-AUC（针对极度不平衡信贷违约场景）
    - 绝不触碰 Blind Test。

    参数：
        x_train (pd.DataFrame): 训练集特征矩阵。
        y_train (np.ndarray): 训练集标签。
        x_val (pd.DataFrame): 验证集特征矩阵。
        y_val (np.ndarray): 验证集标签。
        base_params (dict[str, Any]): 基础 LightGBM 参数字典。
        n_trials (int): Optuna 寻优试验轮数。
        num_boost_round (int): 单次试验最大迭代树数。
        early_stopping_rounds (int): 验证集早停耐心轮数。
        seed (int): 随机种子。

    返回：
        tuple[dict[str, Any], dict[str, Any]]: (最优参数字典, 寻优审计记录)。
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
    功能说明：执行端到端确定性训练，导出纯文本 lgbm_model.txt 与可审计
    model_metadata.json。训练与在线推理 100% 共享 feature_pipeline.py，
    彻底消除 Training-Serving Skew 与反序列化攻击面。

    参数：
        data_path (Path): 原始训练集 CSV 路径。
        artifacts_dir (Path): 模型与元数据导出目录。
        model_version (str): 语义化模型版本标识。
        target_recall (float): 验证集动态阈值锁定的目标坏账召回率。
        delinquency_cap (int): 逾期次数截断上限。
        imbalance_strategy (ImbalanceStrategy): 不平衡处理策略（none/balanced）。
        num_boost_round (int): 最大迭代轮数。
        early_stopping_rounds (int): 验证集早停耐心轮数。
        seed (int): 全局随机种子。
        enable_optuna (bool): 是否开启 Optuna 超参寻优。
        optuna_trials (int): Optuna 寻优试验轮数。

    返回：
        dict[str, Any]: 已落盘的完整模型元数据与盲测指标字典。
    """
    cleaned_df, cleaning_audit = load_and_clean_raw_dataset(data_path)
    y_all = cleaned_df[TARGET_COLUMN].to_numpy(dtype=int)

    # 严格三层分层切分: 60% Train / 20% Val / 20% Blind Test（防止早停与阈值泄漏）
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

    # 固化 W11-W12 PSI/CSI 监控基线（特征 CSI 基于训练集，分数 PSI 基于样本外验证集）
    feature_csi_bins = {
        col: compute_quantile_bins_baseline(x_train[col].to_numpy(dtype=float))
        for col in VALID_FEATURES
    }
    score_psi_bins = compute_quantile_bins_baseline(val_prob)

    # 仅导出纯文本 LightGBM 原生模型产物（零 pickle/joblib 反序列化攻击面）
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact_filename = "lgbm_model.txt"
    model_path = artifacts_dir / artifact_filename
    booster.save_model(str(model_path), num_iteration=best_iter)
    artifact_sha256 = compute_file_sha256(model_path)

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
            "source_sha256": compute_file_sha256(data_path),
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

    meta_path = artifacts_dir / METADATA_FILENAME
    meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return metadata


def _parse_args() -> argparse.Namespace:
    """
    功能说明：解析命令行训练参数。

    返回：
        argparse.Namespace: 解析后的 CLI 参数对象。
    """
    parser = argparse.ArgumentParser(
        description="训练确定性 16 特征 LightGBM 违约预测模型 "
        "(支持干净基线与 --tune Optuna)"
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
    """功能说明：离线训练 CLI 主入口，执行训练并打印可回填 EVAL-01 的真实盲测指标。"""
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
        f"模型版本      : {meta['model_version']} "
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
