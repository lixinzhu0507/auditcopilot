"""
第四步：LLM 欺诈检测（核心）
严格复现论文 Figure 1（真实数据模式）和 Figure 2（合成数据模式）的 Prompt，
用 DeepSeek 替换 LLaMA/Gemma/Mistral。
"""
import json
import time
import re
from config import llm_call, API_SLEEP_SECONDS, PROGRESS_INTERVAL


SYSTEM_PROMPT_PRIVATE = """你是一名专业财务审计师，专精日记账测试（JET）和欺诈检测。

数据集背景：
- 数据集总交易数：{total_transactions}
- Isolation Forest 检测异常数：{total_if_anomalies}（{if_anomaly_rate}）
- 金额统计：
  均值：{amount_mean} | 中位数：{amount_median}
  95百分位：{amount_q95} | 99百分位：{amount_q99}
  范围：{amount_min} 至 {amount_max}
- 最大付款周期：{payment_period_max} 天
- 系统用户总数：{total_users}
- 科目总数：{total_accounts}

异常检测标准：
1. 金额异常：金额极高/极低，与典型交易明显偏离
2. 整数偏差：大额整数（1000, 5000, 10000...）无合理业务说明
3. 用户行为：低频用户（历史交易少）处理高额交易
4. 时间异常：付款周期极长或极短，或非工作时间录入
5. 科目异常：不寻常的科目组合或高度集中
6. 统计离群：数值远超正态分布范围
7. 业务逻辑违规：不符合商业逻辑的交易

回复格式：只能输出如下 JSON，不得包含任何其他文字：
{{"anomaly": 0, "explanation": "正常交易，原因：..."}}
或
{{"anomaly": 1, "explanation": "异常原因：具体说明"}}

保持保守判断——只标记明确的异常。提供具体、可操作的解释。"""

USER_PROMPT_PRIVATE = """交易数据：
{transaction_data}

Isolation Forest 参考：{if_status}（分数：{if_score:.4f}）

补充上下文：
- 该用户（{user_id}）历史共有 {user_tx_count} 笔交易
- 本笔金额（{abs_amount:.2f}）处于数据集第 {amount_percentile} 百分位

请评估是否存在异常，仅输出 JSON。"""


SYSTEM_PROMPT_SYNTHETIC = """你是一名专业财务审计师，正在审查一笔日记账分录（可能包含多笔明细交易）。

每笔交易提供以下工程特征：
- promptly：1=0-9天（未触发）、2=10-29天（已触发）、3=≥30天（已触发）
- weekend：0=周一至五（未触发）、1=周六（已触发）、2=周日（已触发）
- nwh：0=工作时间（未触发）、1=非工作时间（已触发）
- top_n：0=未进入高频用户名单（未触发）、1=已触发
- high_cash：0=非高额现金（未触发）、1=已触发

触发规则：
- promptly 为 2 或 3 → 触发
- weekend 为 1 或 2 → 触发
- nwh、top_n 或 high_cash 等于 1 → 触发

判断规则：当且仅当 2 个或以上标志触发时，标记 anomaly = 1。

回复格式：只输出如下 JSON，以 <|endofanalysis|> 结束：
{{
  "anomaly": 0 或 1,
  "confidence": 0.0到1.0之间的小数,
  "explanation": "简短说明"
}}
<|endofanalysis|>"""

USER_PROMPT_SYNTHETIC = """交易数据：
{transaction_data}

JET 特征标志：
- promptly={promptly}（{'触发' if promptly >= 2 else '未触发'}）
- weekend={weekend}（{'触发' if weekend >= 1 else '未触发'}）
- nwh={nwh}（{'触发' if nwh == 1 else '未触发'}）
- top_n={top_n}（{'触发' if top_n == 1 else '未触发'}）
- high_cash={high_cash}（{'触发' if high_cash == 1 else '未触发'}）

Isolation Forest 参考：{if_status}（分数：{if_score:.4f}）

请按规则判断并输出 JSON。"""


class LLMAuditDetector:
    def __init__(self):
        self._stats_cache = {}

    def _format_transaction_data(self, posting_group: list) -> str:
        """将 posting_id 的所有交易行格式化为紧凑 JSON 字符串。"""
        rows = []
        for row in posting_group:
            rows.append({
                "date": str(row.get("date", ""))[:10],
                "cd": str(row.get("cd_flag", "")),
                "amount": round(float(row.get("amount", 0.0)), 2),
                "account": str(row.get("account_id", "")),
                "user": str(row.get("user_id", "")),
                "tax": round(float(row.get("tax_rate", 0.0)), 4),
                "memo": str(row.get("memo", ""))[:50]
            })
        return json.dumps(rows, ensure_ascii=False, indent=2)

    def _parse_response(self, raw: str, mode: str) -> dict:
        """
        解析 LLM 输出的 JSON，兼容带 <|endofanalysis|> 的合成模式。
        失败时返回 parse_error=True，anomaly 默认 0。
        """
        # 移除结束标记
        text = raw.replace("<|endofanalysis|>", "").strip()

        # 提取 JSON 块
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if not json_match:
            return {"anomaly": 0, "confidence": 0.5,
                    "explanation": "解析失败：无有效JSON", "parse_error": True}

        try:
            parsed = json.loads(json_match.group())
            anomaly = int(parsed.get("anomaly", 0))
            confidence = float(parsed.get("confidence", 0.8 if anomaly else 0.2))
            explanation = str(parsed.get("explanation", ""))
            return {
                "anomaly": anomaly,
                "confidence": confidence,
                "explanation": explanation,
                "parse_error": False
            }
        except (json.JSONDecodeError, ValueError) as e:
            return {"anomaly": 0, "confidence": 0.5,
                    "explanation": f"解析失败：{str(e)[:60]}", "parse_error": True}

    def analyze_transaction(self, posting_row: dict, posting_group: list,
                            tx_context: dict, global_stats: dict,
                            jet_flags: dict = None,
                            mode: str = "private") -> dict:
        """
        对单笔 posting 调用 LLM。
        posting_row: 聚合后的代表行（含 if_score, if_status 等）
        posting_group: 该 posting_id 的所有原始交易行列表
        """
        tx_data_str = self._format_transaction_data(posting_group)

        if mode == "synthetic" and jet_flags:
            sys_prompt = SYSTEM_PROMPT_SYNTHETIC.format(**global_stats)
            # 手动构建 user prompt（避免 f-string 中 if 语句）
            flags = jet_flags
            triggered = []
            if flags["promptly"] >= 2: triggered.append("promptly")
            if flags["weekend"] >= 1:  triggered.append("weekend")
            if flags["nwh"] == 1:      triggered.append("nwh")
            if flags["top_n"] == 1:    triggered.append("top_n")
            if flags["high_cash"] == 1: triggered.append("high_cash")

            user_prompt = f"""交易数据：
{tx_data_str}

JET 特征标志：
- promptly={flags['promptly']}（{'触发' if flags['promptly'] >= 2 else '未触发'}）
- weekend={flags['weekend']}（{'触发' if flags['weekend'] >= 1 else '未触发'}）
- nwh={flags['nwh']}（{'触发' if flags['nwh'] == 1 else '未触发'}）
- top_n={flags['top_n']}（{'触发' if flags['top_n'] == 1 else '未触发'}）
- high_cash={flags['high_cash']}（{'触发' if flags['high_cash'] == 1 else '未触发'}）

已触发标志：{', '.join(triggered) if triggered else '无'}（共{len(triggered)}个）

Isolation Forest 参考：{posting_row.get('if_status', 'NORMAL')}（分数：{float(posting_row.get('if_score', 0.0)):.4f}）

请按规则判断并输出 JSON，以 <|endofanalysis|> 结束。"""

        else:
            sys_prompt = SYSTEM_PROMPT_PRIVATE.format(**global_stats)
            user_prompt = USER_PROMPT_PRIVATE.format(
                transaction_data=tx_data_str,
                if_status=posting_row.get("if_status", "NORMAL"),
                if_score=float(posting_row.get("if_score", 0.0)),
                user_id=str(posting_row.get("user_id", "")),
                user_tx_count=tx_context.get("user_tx_count", 1),
                abs_amount=tx_context.get("abs_amount", 0.0),
                amount_percentile=tx_context.get("amount_percentile", 50.0)
            )

        raw = llm_call(sys_prompt, user_prompt)
        parsed = self._parse_response(raw, mode)

        # 重试一次（解析失败时）
        if parsed.get("parse_error"):
            raw2 = llm_call(sys_prompt, user_prompt)
            parsed2 = self._parse_response(raw2, mode)
            if not parsed2.get("parse_error"):
                parsed = parsed2
                raw = raw2

        return {
            "posting_id": str(posting_row.get("posting_id", "")),
            "anomaly": parsed["anomaly"],
            "confidence": parsed["confidence"],
            "explanation": parsed["explanation"],
            "parse_error": parsed.get("parse_error", False),
            "llm_raw": raw
        }

    def analyze_batch(self, agg_df, posting_groups: dict,
                      global_stats: dict, context_builder,
                      jet_flags_map: dict = None,
                      mode: str = "private") -> list:
        """
        批量分析所有 posting，返回结果列表。
        每处理 PROGRESS_INTERVAL 笔打印进度。
        """
        results = []
        total = len(agg_df)

        for i, (_, row) in enumerate(agg_df.iterrows()):
            pid = str(row["posting_id"])
            posting_group = posting_groups.get(pid, [row.to_dict()])
            tx_context = context_builder.build_transaction_context(row.to_dict())
            jet_flags = jet_flags_map.get(pid) if jet_flags_map else None

            result = self.analyze_transaction(
                posting_row=row.to_dict(),
                posting_group=posting_group,
                tx_context=tx_context,
                global_stats=global_stats,
                jet_flags=jet_flags,
                mode=mode
            )

            # 附加元数据
            result["if_score"] = float(row.get("if_score", 0.0))
            result["if_anomaly"] = int(row.get("if_anomaly", 0))
            result["label"] = int(row.get("label", -1))

            results.append(result)

            if (i + 1) % PROGRESS_INTERVAL == 0:
                print(f"  [进度] 已分析 {i+1}/{total} 笔...")

            time.sleep(API_SLEEP_SECONDS)

        return results
