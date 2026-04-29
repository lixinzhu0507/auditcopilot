"""
第二步：Isolation Forest 预筛
严格复现论文「IF hint」：不做最终判断，只给 LLM 提供参考信号。
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from config import IF_CONTAMINATION, IF_N_ESTIMATORS, IF_RANDOM_STATE


class IsolationForestDetector:
    def __init__(self, contamination: float = IF_CONTAMINATION):
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            random_state=IF_RANDOM_STATE,
            n_estimators=IF_N_ESTIMATORS,
            n_jobs=-1
        )
        self._amount_mean = None
        self._amount_std = None
        self._user_tx_counts = None

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        特征：amount, tax_rate, hour_of_day, day_of_week,
              user_tx_count, amount_z_score, balance_diff
        返回新增 if_score / if_anomaly / if_status 列的 DataFrame。
        """
        df = df.copy()

        # 用户交易频次
        user_counts = df.groupby("user_id")["posting_id"].transform("count")
        df["user_tx_count"] = user_counts

        # 金额 Z-score
        self._amount_mean = df["amount"].mean()
        self._amount_std = df["amount"].std() + 1e-9
        df["amount_z_score"] = (df["amount"] - self._amount_mean) / self._amount_std

        # 构建特征矩阵
        feature_cols = [
            "amount", "tax_rate", "hour", "day_of_week",
            "user_tx_count", "amount_z_score", "balance_diff", "is_weekend"
        ]
        # 确保列存在
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0.0

        X = df[feature_cols].fillna(0).values

        # 训练并预测
        scores = self.model.fit(X).score_samples(X)   # 负值，越小越异常
        preds = self.model.predict(X)                 # -1=异常, 1=正常

        df["if_score"] = scores
        df["if_anomaly"] = (preds == -1).astype(int)
        df["if_status"] = df["if_anomaly"].map({1: "ANOMALY", 0: "NORMAL"})

        n_anomaly = df["if_anomaly"].sum()
        rate = n_anomaly / len(df) * 100
        print(f"  ✓ 检测到 {n_anomaly} 个疑似异常（占比{rate:.2f}%）")
        return df

    def get_summary(self, df: pd.DataFrame) -> dict:
        """返回供 Prompt 使用的全局 IF 统计。"""
        return {
            "total_if_anomalies": int(df["if_anomaly"].sum()),
            "if_anomaly_rate": f"{df['if_anomaly'].mean()*100:.2f}%"
        }
