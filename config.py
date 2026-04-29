"""
AuditCopilot 配置文件
DeepSeek API 接入 + 全局阈值设置
"""
import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# DeepSeek API 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-21524104bd3b413cbd51157a9e139594")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 512

# Isolation Forest 配置
IF_CONTAMINATION = 0.01   # 预期异常率 1%
IF_N_ESTIMATORS = 100
IF_RANDOM_STATE = 42

# JET 规则阈值
JET_MIN_FLAGS = 2          # ≥2 个 flag 触发则判异常

# 数据生成配置
SYNTHETIC_N_POSTINGS = 5000
SYNTHETIC_ANOMALY_RATE = 0.01   # 1% 异常率 = 50 条

# 非工作时间：0-6点 或 20点后
NWH_START_HOUR = 20
NWH_END_HOUR = 6

# high_cash 阈值百分位
HIGH_CASH_PERCENTILE = 99

# top_n 用户阈值（前5%高频用户）
TOP_N_PERCENTILE = 95

# API 限流控制
API_SLEEP_SECONDS = 0.2
API_MAX_RETRIES = 3
API_RETRY_BASE_DELAY = 2.0

# 进度打印间隔
PROGRESS_INTERVAL = 50

# 初始化 OpenAI 客户端（兼容 DeepSeek）
client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL
)


def llm_call(system_prompt: str, user_prompt: str, retries: int = API_MAX_RETRIES) -> str:
    """
    调用 DeepSeek API，带指数退避重试。
    """
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt}
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS
            )
            return response.choices[0].message.content
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate" in err_str.lower():
                delay = API_RETRY_BASE_DELAY * (2 ** attempt)
                print(f"  [限流] 等待 {delay:.1f}s 后重试（第{attempt+1}次）...")
                time.sleep(delay)
            elif attempt < retries - 1:
                print(f"  [API错误] {err_str[:80]}，重试...")
                time.sleep(1.0)
            else:
                raise
    raise RuntimeError(f"LLM 调用失败，已重试 {retries} 次")
