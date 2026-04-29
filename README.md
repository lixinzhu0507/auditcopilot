# AuditCopilot — 基于 LLM 的日记账欺诈检测系统

> 复现论文：**AuditCopilot** (arxiv 2512.02726, DFKI 德国人工智能研究中心)
> 用 **DeepSeek API** 替换原文 LLaMA/Gemma/Mistral，完整实现三层检测架构

---

## 背景

复式记账（Double-Entry Bookkeeping）中，每笔交易都有借贷两方记录。审计师用「日记账测试（JET）」检测异常，但传统规则引擎误报率极高（论文数据：FP=942）。

AuditCopilot 用 LLM 替代规则引擎，将误报降至 FP=12（Mistral-8B），并为每条判断输出自然语言解释，提升审计可解释性。

| 方法 | Precision | Recall | F1 | FP |
|------|-----------|--------|----|----|
| JET 规则基线（论文） | 0.53 | 0.90 | 0.50 | 942 |
| Isolation Forest | 0.61 | 0.98 | 0.68 | 169 |
| **DeepSeek (本项目)** | **?** | **?** | **?** | **?** |
| 论文最优 (Mistral-8B) | 0.90 | 0.98 | 0.94 | 12 |

---

## 架构

```
日记账数据 (CSV)
      │
      ▼
┌─────────────────────────────────────────────┐
│  第一层：Isolation Forest 预筛               │
│  输出 if_score / if_status 作为 LLM 参考信号 │
└─────────────────────┬───────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│  第二层：统计上下文构建                       │
│  全局金额分布 + 用户行为画像 + JET flags      │
└─────────────────────┬───────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│  第三层：DeepSeek LLM 判断（核心）            │
│  Figure 1 Prompt（真实数据）                 │
│  Figure 2 Prompt（合成数据）                 │
│  输出：anomaly 0/1 + 中文解释               │
└─────────────────────┬───────────────────────┘
                      │
                      ▼
              评估 + 可视化报告
```

---

## 项目结构

```
auditcopilot/
├── main.py                        # 入口，运行完整检测流水线
├── config.py                      # DeepSeek 配置、阈值设置
├── dashboard.py                   # Streamlit 可视化仪表盘
├── pipeline/
│   ├── step1_data_loader.py       # 数据加载与标准化
│   ├── step2_isolation_forest.py  # Isolation Forest 预筛
│   ├── step3_context_builder.py   # 构建全局统计上下文
│   ├── step4_llm_detector.py      # LLM 欺诈判断（核心）
│   └── step5_evaluator.py         # 评估指标计算与对比
├── baselines/
│   └── jet_baseline.py            # JET 规则基线（对比用）
├── data/
│   ├── generate_synthetic.py      # 合成数据生成脚本
│   └── synthetic_je.csv           # 合成日记账数据（5000条，含标注）
├── .env.example                   # API Key 配置模板
└── requirements.txt
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 DeepSeek API Key
# 申请地址：https://platform.deepseek.com
```

`.env` 内容：
```
DEEPSEEK_API_KEY=your_api_key_here
```

### 3. 运行检测

```bash
# 小规模测试（50笔，约1分钟，费用忽略不计）
python -X utf8 main.py --demo --sample 50

# 中等规模（200笔，约3分钟，≈¥0.2）
python -X utf8 main.py --demo --sample 200

# 全量运行（5000笔，≈40分钟，≈¥3-5）
python -X utf8 main.py --demo
```

> Windows 必须加 `-X utf8`，否则中文输出报编码错误

### 4. 启动可视化仪表盘

```bash
streamlit run dashboard.py
```

浏览器打开 `http://localhost:8501`

---

## 数据格式

### 标准字段

| 字段 | 说明 | 示例 |
|------|------|------|
| `posting_id` | 过账ID（每组含多笔交易） | P00001 |
| `date` | 交易日期 | 2024-03-15 |
| `time` | 过账时间 | 14:32:01 |
| `cd_flag` | 借贷标志 | D（借）/ C（贷）|
| `amount` | 金额（正数） | 5000.00 |
| `account_id` | 科目代码 | A042 |
| `user_id` | 录入人员ID | U018 |
| `tax_rate` | 税率（0.0-1.0） | 0.13 |
| `currency` | 货币代码 | CNY |
| `memo` | 摘要文本 | 采购付款 |
| `label` | 标注（合成数据有） | 0=正常，1=异常 |

### 合成数据的欺诈模式

生成 5000 个 posting_id，其中 1%（50条）为异常，涵盖：

- **金额异常**：单笔超过 99 百分位 3 倍
- **整数偏差**：大额整数（10000、50000）无合理摘要
- **非工作时间**：凌晨 0-5 点或周末录入
- **低频用户大额**：历史仅 2-3 笔的用户录入高额记录
- **税率异常**：税率为 0 或超过 0.5
- **借贷不平衡**：同一 posting_id 借贷差额 > 1 元
- **异常摘要**：memo 为空或含特殊字符

---

## 输出说明

### 终端输出

```
[第1步] 加载数据...
  ✓ 5000 个 posting_ids，共 12,847 笔交易明细

[第2步] Isolation Forest 预筛...
  ✓ 检测到 52 个疑似异常（占比1.04%）

[第3步] 构建统计上下文...
  ✓ 金额均值：¥1,234 | 95百分位：¥8,500 | 用户数：87

[第4步] LLM 分析（DeepSeek）...
  [进度] 已分析 500/5000 笔...

[第5步] 评估结果...
```

### 结果文件

```
outputs/
├── audit_report_YYYYMMDD_HHMMSS.md   # 人类可读报告（含 Top10 高危 + 误报分析）
└── results_YYYYMMDD_HHMMSS.json      # 每笔交易详细判断
```

JSON 结构示例：
```json
{
  "posting_id": "P04231",
  "anomaly": 1,
  "confidence": 0.92,
  "explanation": "该用户(U042)历史仅有3笔交易，本次录入金额¥85,000处于数据集第99.8百分位，且为非工作时间（凌晨2:17）录入。",
  "if_score": -0.312,
  "if_anomaly": 1,
  "label": 1
}
```

---

## 可视化仪表盘

`streamlit run dashboard.py` 后提供四个 Tab：

| Tab | 内容 |
|-----|------|
| 📊 概览 | 指标卡 + 混淆矩阵 + Top 10 高危交易 |
| 🚨 异常明细 | 按置信度/类型筛选，展开查看 LLM 解释，标注 TP/FP/FN/TN |
| 📈 可视化分析 | 置信度分布 + IF 分数散点图 + 饼图 |
| 🏆 方法对比 | 复现论文 Table 1，F1 + FP 对比图 |

---

## 成本估算

| 规模 | 笔数 | 耗时 | 费用（DeepSeek） |
|------|------|------|-----------------|
| 小测试 | 50 | ~1 分钟 | < ¥0.05 |
| 中等 | 200 | ~3 分钟 | ~¥0.2 |
| 全量 | 5000 | ~40 分钟 | ~¥3-5 |

---

## 技术栈

- **LLM**：DeepSeek API（`deepseek-chat`，兼容 OpenAI 格式）
- **异常检测**：scikit-learn Isolation Forest
- **数据处理**：pandas、numpy
- **可视化**：Streamlit + Plotly
- **评估**：sklearn.metrics

---

## 参考论文

```
AuditCopilot: LLM-Powered Audit Agents for Fraud Detection in Financial Data
DFKI German Research Center for Artificial Intelligence, 2024
arxiv: 2512.02726
```

---

## License

MIT
