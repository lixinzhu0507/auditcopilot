"""
生成合成日记账数据集（synthetic_je.csv）
5000 个 posting_id，1% 为异常（50个），包含论文描述的7种欺诈模式。
"""
import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

N_POSTINGS = 5000
N_ANOMALY = 50      # 1%
N_NORMAL = N_POSTINGS - N_ANOMALY

CURRENCIES = ["CNY", "USD", "EUR"]
ACCOUNTS_NORMAL = [f"A{i:03d}" for i in range(1, 100)]
ACCOUNTS_UNUSUAL = [f"A{i:03d}" for i in range(200, 220)]   # 不寻常科目
USERS_NORMAL = [f"U{i:03d}" for i in range(1, 80)]
USERS_LOW_FREQ = [f"U{i:03d}" for i in range(900, 920)]     # 低频用户
NORMAL_MEMOS = [
    "采购付款", "销售收入", "工资发放", "税款缴纳", "租金支付",
    "办公费用", "差旅报销", "水电费", "维修费用", "广告费",
    "咨询费", "运输费", "物料采购", "设备维护", "培训费用"
]

START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 12, 31)


def random_date(start=START_DATE, end=END_DATE):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))


def random_worktime():
    """正常工作时间：周一到周五，8-18点"""
    while True:
        d = random_date()
        if d.weekday() < 5:  # 工作日
            h = random.randint(8, 17)
            m = random.randint(0, 59)
            s = random.randint(0, 59)
            return d, f"{h:02d}:{m:02d}:{s:02d}"


def make_posting(posting_id, label=0, fraud_type=None):
    """生成单个 posting 的所有明细行。"""
    rows = []
    n_lines = random.randint(2, 4)  # 每个 posting 2-4 条明细

    if label == 0:
        # 正常交易
        d, t = random_worktime()
        amount = abs(np.random.lognormal(mean=7.0, sigma=1.0))  # 均值约 ~1096
        user_id = random.choice(USERS_NORMAL)
        account_id = random.choice(ACCOUNTS_NORMAL)
        tax_rate = round(random.uniform(0.06, 0.13), 2)
        memo = random.choice(NORMAL_MEMOS)
        currency = random.choice(CURRENCIES)

    else:
        # 异常交易，根据 fraud_type 注入欺诈特征
        d, t = random_worktime()
        amount = abs(np.random.lognormal(mean=7.0, sigma=1.0))
        user_id = random.choice(USERS_NORMAL)
        account_id = random.choice(ACCOUNTS_NORMAL)
        tax_rate = round(random.uniform(0.06, 0.13), 2)
        memo = random.choice(NORMAL_MEMOS)
        currency = random.choice(CURRENCIES)

        if fraud_type == "high_amount":
            amount = random.uniform(80000, 250000)    # 异常大额

        elif fraud_type == "round_number":
            amount = random.choice([10000, 50000, 100000, 200000])
            memo = ""   # 无摘要

        elif fraud_type == "non_work_time":
            # 凌晨 0-5 点
            d = random_date()
            h = random.randint(0, 4)
            t = f"{h:02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d}"
            amount = abs(np.random.lognormal(mean=8.5, sigma=0.5))

        elif fraud_type == "low_freq_user":
            user_id = random.choice(USERS_LOW_FREQ)
            amount = random.uniform(50000, 200000)

        elif fraud_type == "bad_tax":
            tax_rate = random.choice([0.0, round(random.uniform(0.55, 0.99), 2)])

        elif fraud_type == "balance_off":
            amount = abs(np.random.lognormal(mean=7.5, sigma=0.8))
            # balance_off 通过不平衡的借贷金额实现，在下面特殊处理

        elif fraud_type == "bad_memo":
            memo = random.choice(["", "???", "##ERR##", "TEST", ""])

        elif fraud_type == "weekend_night":
            # 周末 + 深夜
            while True:
                d = random_date()
                if d.weekday() >= 5: break
            h = random.randint(22, 23)
            t = f"{h:02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d}"
            amount = abs(np.random.lognormal(mean=8.0, sigma=0.6))

    # 构建借贷行
    if fraud_type == "balance_off" and label == 1:
        # 故意制造借贷不平衡
        debit_amount = round(amount, 2)
        credit_amount = round(amount + random.uniform(5, 50), 2)
        rows.append({
            "posting_id": posting_id, "date": d.strftime("%Y-%m-%d"), "time": t,
            "cd_flag": "D", "amount": debit_amount, "account_id": account_id,
            "user_id": user_id, "tax_rate": tax_rate, "currency": currency,
            "memo": memo, "label": label
        })
        rows.append({
            "posting_id": posting_id, "date": d.strftime("%Y-%m-%d"), "time": t,
            "cd_flag": "C", "amount": credit_amount, "account_id": random.choice(ACCOUNTS_NORMAL),
            "user_id": user_id, "tax_rate": tax_rate, "currency": currency,
            "memo": memo, "label": label
        })
    else:
        # 标准借贷平衡
        amount = round(amount, 2)
        for i in range(n_lines):
            cd = "D" if i % 2 == 0 else "C"
            acc = account_id if i == 0 else random.choice(ACCOUNTS_NORMAL)
            rows.append({
                "posting_id": posting_id, "date": d.strftime("%Y-%m-%d"), "time": t,
                "cd_flag": cd, "amount": amount, "account_id": acc,
                "user_id": user_id, "tax_rate": tax_rate, "currency": currency,
                "memo": memo, "label": label
            })

    return rows


def generate():
    all_rows = []
    fraud_types = [
        "high_amount", "round_number", "non_work_time", "low_freq_user",
        "bad_tax", "balance_off", "bad_memo", "weekend_night"
    ]

    # 生成正常数据
    for i in range(N_NORMAL):
        pid = f"P{i+1:05d}"
        all_rows.extend(make_posting(pid, label=0))

    # 生成异常数据
    for i in range(N_ANOMALY):
        pid = f"P{N_NORMAL+i+1:05d}"
        ftype = fraud_types[i % len(fraud_types)]
        all_rows.extend(make_posting(pid, label=1, fraud_type=ftype))

    df = pd.DataFrame(all_rows)
    # 打乱顺序
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    out_path = "E:/claude/auditcopilot/data/synthetic_je.csv"
    df.to_csv(out_path, index=False)
    print(f"✓ 合成数据已保存：{out_path}")
    print(f"  总行数：{len(df)}，posting_ids：{df['posting_id'].nunique()}")
    print(f"  异常数：{df[df['label']==1]['posting_id'].nunique()}，"
          f"正常数：{df[df['label']==0]['posting_id'].nunique()}")
    return df


if __name__ == "__main__":
    generate()
