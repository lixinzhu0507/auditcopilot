"""
第一步：数据加载与标准化
支持合成数据（含标注）和模拟真实数据（无标注）
"""
import pandas as pd
import numpy as np
from pathlib import Path


class DataLoader:
    REQUIRED_COLUMNS = [
        "posting_id", "date", "time", "cd_flag", "amount",
        "account_id", "user_id", "tax_rate", "currency", "memo"
    ]

    def load(self, filepath: str) -> pd.DataFrame:
        """读取 CSV，标准化列名，处理缺失值。"""
        df = pd.read_csv(filepath, dtype={"posting_id": str, "account_id": str,
                                           "user_id": str, "memo": str})

        # 标准化列名
        df.columns = df.columns.str.strip().str.lower()

        # 补充缺失列
        if "label" not in df.columns:
            df["label"] = -1   # -1 表示未标注

        # 解析日期时间
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["time"] = df["time"].astype(str)

        # 解析时间中的小时
        df["hour"] = df["time"].apply(self._parse_hour)
        df["day_of_week"] = df["date"].dt.dayofweek   # 0=周一, 6=周日
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

        # 清洗金额
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").abs()
        df["tax_rate"] = pd.to_numeric(df["tax_rate"], errors="coerce").fillna(0.0)

        # 填充缺失
        df["memo"] = df["memo"].fillna("").astype(str)
        df["currency"] = df["currency"].fillna("CNY")

        print(f"  ✓ 加载 {len(df)} 条交易明细，{df['posting_id'].nunique()} 个 posting_ids")
        return df

    def _parse_hour(self, time_str: str) -> int:
        try:
            return int(str(time_str).split(":")[0])
        except Exception:
            return 12

    def group_by_posting(self, df: pd.DataFrame) -> dict:
        """
        将 DataFrame 转为 {posting_id: [transaction列表]} 的字典。
        """
        groups = {}
        for pid, group in df.groupby("posting_id"):
            groups[str(pid)] = group.to_dict(orient="records")
        return groups

    def compute_debit_credit_balance(self, group: list) -> float:
        """
        计算同一 posting_id 下借贷总额差异。
        复式记账理论：借方合计 = 贷方合计，差异>1元视为异常。
        """
        debit = sum(row["amount"] for row in group
                    if str(row.get("cd_flag", "")).upper() == "D")
        credit = sum(row["amount"] for row in group
                     if str(row.get("cd_flag", "")).upper() == "C")
        return abs(debit - credit)

    def aggregate_by_posting(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        按 posting_id 聚合，生成每个 posting 的代表性特征行（用于 IF 建模）。
        """
        records = []
        for pid, group in df.groupby("posting_id"):
            g = group.copy()
            balance_diff = self.compute_debit_credit_balance(g.to_dict("records"))
            rec = {
                "posting_id": str(pid),
                "date": g["date"].iloc[0],
                "hour": g["hour"].iloc[0],
                "day_of_week": g["day_of_week"].iloc[0],
                "is_weekend": g["is_weekend"].iloc[0],
                "amount": g["amount"].max(),            # 取最大金额代表该分录
                "amount_sum": g["amount"].sum(),
                "tx_count": len(g),
                "tax_rate": g["tax_rate"].iloc[0],
                "user_id": g["user_id"].iloc[0],
                "account_id": g["account_id"].iloc[0],
                "currency": g["currency"].iloc[0],
                "memo": g["memo"].iloc[0],
                "balance_diff": balance_diff,
                "label": int(g["label"].max())          # 任一行有异常则整条异常
            }
            records.append(rec)

        agg_df = pd.DataFrame(records)
        return agg_df
