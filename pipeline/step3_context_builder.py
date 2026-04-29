"""
第三步：构建统计上下文
论文核心贡献之一：移除 Stats 后 recall 从 0.98 崩至 0.07。
"""
import pandas as pd
import numpy as np


class ContextBuilder:
    def build_global_stats(self, df: pd.DataFrame, if_summary: dict = None) -> dict:
        """
        计算全局统计，填入 Prompt 的 DATASET CONTEXT 部分。
        """
        amounts = df["amount"].dropna()
        # 计算最大付款周期（天）
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"], errors="coerce").dropna()
            if len(dates) > 1:
                payment_period_max = int((dates.max() - dates.min()).days)
            else:
                payment_period_max = 0
        else:
            payment_period_max = 0

        stats = {
            "total_transactions": len(df),
            "amount_mean": round(float(amounts.mean()), 2),
            "amount_median": round(float(amounts.median()), 2),
            "amount_q95": round(float(amounts.quantile(0.95)), 2),
            "amount_q99": round(float(amounts.quantile(0.99)), 2),
            "amount_min": round(float(amounts.min()), 2),
            "amount_max": round(float(amounts.max()), 2),
            "payment_period_max": payment_period_max,
            "total_users": int(df["user_id"].nunique()),
            "total_accounts": int(df["account_id"].nunique()),
        }

        if if_summary:
            stats.update(if_summary)
        else:
            stats["total_if_anomalies"] = 0
            stats["if_anomaly_rate"] = "0.00%"

        # 预计算用户交易次数（加速后续逐条查询）
        self._user_tx_counts = df.groupby("user_id").size().to_dict()
        self._global_amounts = amounts.values

        return stats

    def build_transaction_context(self, row: dict, df: pd.DataFrame = None) -> dict:
        """
        为单笔交易（posting 聚合行）构建个性化上下文。
        """
        user_id = str(row.get("user_id", ""))
        amount = float(row.get("amount", 0.0))

        # 用户历史交易次数
        if hasattr(self, "_user_tx_counts"):
            user_tx_count = self._user_tx_counts.get(user_id, 1)
        elif df is not None:
            user_tx_count = int((df["user_id"] == user_id).sum())
        else:
            user_tx_count = 1

        # 金额百分位
        if hasattr(self, "_global_amounts") and len(self._global_amounts) > 0:
            pct = float(np.searchsorted(np.sort(self._global_amounts), amount)) / len(self._global_amounts) * 100
            amount_percentile = round(pct, 1)
        else:
            amount_percentile = 50.0

        return {
            "user_tx_count": user_tx_count,
            "amount_percentile": amount_percentile,
            "abs_amount": abs(amount)
        }

    def compute_jet_flags(self, row: dict, df: pd.DataFrame,
                          high_cash_threshold: float,
                          top_n_threshold: int) -> dict:
        """
        计算 JET 5 个 flag，供合成模式 Prompt 使用。
        """
        # promptly：付款周期（这里用 posting 与数据集最早日期的差）
        try:
            date = pd.to_datetime(row.get("date"))
            min_date = pd.to_datetime(df["date"].min())
            days_diff = (date - min_date).days
        except Exception:
            days_diff = 0

        if days_diff < 10:
            promptly = 1
        elif days_diff < 30:
            promptly = 2
        else:
            promptly = 3

        # weekend
        dow = int(row.get("day_of_week", 0))
        if dow == 5:
            weekend = 1
        elif dow == 6:
            weekend = 2
        else:
            weekend = 0

        # nwh（非工作时间：0-6点或20点后）
        hour = int(row.get("hour", 12))
        nwh = 1 if (hour < 6 or hour >= 20) else 0

        # top_n（高频用户）
        user_count = self._user_tx_counts.get(str(row.get("user_id", "")), 0)
        top_n = 1 if user_count >= top_n_threshold else 0

        # high_cash
        amount = float(row.get("amount", 0.0))
        high_cash = 1 if amount >= high_cash_threshold else 0

        return {
            "promptly": promptly,
            "weekend": weekend,
            "nwh": nwh,
            "top_n": top_n,
            "high_cash": high_cash
        }
