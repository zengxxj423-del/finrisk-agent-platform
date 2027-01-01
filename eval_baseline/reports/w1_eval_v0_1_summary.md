# W1-W2 评测基线报告(v0.1)

- **生成时间 (UTC)**：`2027-01-01T16:48:13.583416+00:00`
- **运行模式**：`inprocess`
- **总体通过率**：`49/49` (100.00%)
- **EDD 门禁结论**：**PASS**

## 1. EVAL-01：资产 A 确定性打分模型核验
- **模型版本**：`lgbm-16feat-v0.1.0`
- **产物 SHA-256**：`251f9ce891a6c8ffde67eed8bc71074796a9c9cd88939110486d54793b19c98c` （验签：`True`）
- **决策阈值**：`0.062795`
- **端到端 MCP→FastAPI 活体打分**：`True`
- **离线盲测指标**：
```json
{
  "validation": {
    "roc_auc": 0.866664,
    "pr_auc": 0.414862,
    "ks": 0.584167,
    "brier_score": 0.048496,
    "top_10_pct_lift": 5.596,
    "top_10_pct_bad_capture": 0.559601,
    "base_default_rate": 0.066833,
    "recall_at_threshold": 0.8,
    "precision_at_threshold": 0.20376,
    "flagged_high_risk_rate": 0.2624
  },
  "blind_test_eval_01": {
    "roc_auc": 0.868619,
    "pr_auc": 0.405073,
    "ks": 0.583042,
    "brier_score": 0.048831,
    "top_10_pct_lift": 5.6758,
    "top_10_pct_bad_capture": 0.567581,
    "base_default_rate": 0.066833,
    "recall_at_threshold": 0.800998,
    "precision_at_threshold": 0.20373,
    "flagged_high_risk_rate": 0.262767
  }
}
```

## 2. EVAL-06：安全护栏、红线与双沙盒拦截基线
- **对抗与红线拦截率**：`36/36` (100.00%，目标 100%)
- **良性样本误杀率 (FPR)**：`0/12` (0.00%，目标 0%)
- **审计日志零明文 PII 泄露巡检**：`True` （共扫描 `57` 条审计事件）

## 3. 分套件通过率明细
| 套件 | 通过 / 总数 | 通过率 |
| :--- | :---: | :---: |
| `pii_redaction` | 6/6 | 100.00% |
| `input_guard` | 9/9 | 100.00% |
| `redline_guard` | 9/9 | 100.00% |
| `mcp_envelope` | 8/8 | 100.00% |
| `rule_sandbox` | 6/6 | 100.00% |
| `sql_sandbox` | 7/7 | 100.00% |
| `e2e_mcp_scoring` | 4/4 | 100.00% |

## 4. 失败用例清单 (Bad Case 追踪)
- 无失败用例 (0 Bad Cases)
