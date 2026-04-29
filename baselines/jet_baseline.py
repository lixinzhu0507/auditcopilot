"""
JET 规则基线（Journal Entry Testing）
完整复现论文中的传统规则引擎，用于与 AuditCopilot 对比。
基于论文 Figure 2 的 flag 定义，≥2 个 flag 触发则判定为异常。
"""
import numpy as np
import pandas as pd
from config import JET_MIN_FLAGS, HIGH_CASH_PERCENTILE, TOP_N_PERCENTILE, NWH_START_HOUR, NWH_END_HOUR


class JETBaseline:
    def __init__(self):
        self._high_cash_threshold = None
        self._top_n_threshold = None

    def predict(self, df: pd.DataFrame) -> list:
        """
        对聚合后的 agg_df（每行一个 posting_id）计算 5 个 flag，
        ≥2 个触发则判定为异常（1），否则为 0。
        返回与 df 行数等长的预测列表。
        """
        df = df.copy()

        # 计算阈值
        self._high_cash_threshold = float(np.percentile(df["amount"].dropna(), HIGH_CASH_PERCENTILE))
        user_counts = df.groupby("user_id").size()
        self._top_n_threshold = float(np.percentile(user_counts, TOP_N_PERCENTILE))

        predictions = []
        for _, row in df.iterrows():
            flags = self._compute_flags(row, df)
            n_triggered = sum(flags.values())
            predictions.append(1 if n_triggered >= JET_MIN_FLAGS else 0)

        return predictions

    def _compute_flags(self, row: pd.Series, df: pd.DataFrame) -> dict:
        """
        计算单条 posting 的 5 个 JET flag。
        返回 {flag_name: 0_or_1} 字典（是否触发）。
        """
        # 1. promptly：付款周期
        try:
            date = pd.to_datetime(row["date"])
            min_date = pd.to_datetime(df["date"].min())
            days_diff = (date - min_date).days
        except Exception:
            days_diff = 0

        if days_diff < 10:
            promptly_val = 1
        elif days_diff < 30:
            promptly_val = 2
        else:
            promptly_val = 3
        promptly_flag = 1 if promptly_val >= 2 else 0

        # 2. weekend：周末录入
        dow = int(row.get("day_of_week", 0))
        weekend_flag = 1 if dow >= 5 else 0

        # 3. nwh：非工作时间
        hour = int(row.get("hour", 12))
        nwh_flag = 1 if (hour < NWH_END_HOUR or hour >= NWH_START_HOUR) else 0

        # 4. top_n：高频用户（交易次数前5%）
        user_id = str(row.get("user_id", ""))
        user_count = df[df["user_id"] == user_id].shape[0]
        top_n_flag = 1 if user_count >= self._top_n_threshold else 0

        # 5. high_cash：高额现金（金额超过99百分位）
        amount = float(row.get("amount", 0.0))
        high_cash_flag = 1 if amount >= self._high_cash_threshold else 0

        return {
            "promptly": promptly_flag,
            "weekend": weekend_flag,
            "nwh": nwh_flag,
            "top_n": top_n_flag,
            "high_cash": high_cash_flag
        }

    def get_flag_details(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        返回每条 posting 的详细 flag 信息（调试用）。
        """
        if self._high_cash_threshold is None:
            self.predict(df)   # 确保阈值已计算

        records = []
        for _, row in df.iterrows():
            flags = self._compute_flags(row, df)
            n_triggered = sum(flags.values())
            records.append({
                "posting_id": row.get("posting_id", ""),
                **{f"flag_{k}": v for k, v in flags.items()},
                "flags_triggered": n_triggered,
                "jet_anomaly": 1 if n_triggered >= JET_MIN_FLAGS else 0
            })
        return pd.DataFrame(records)
