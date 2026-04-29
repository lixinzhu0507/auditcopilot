"""
AuditCopilot 主流程入口
完整复现论文三层检测架构：Isolation Forest + 统计上下文 + LLM判断

用法：
  python main.py --demo                   # 内置合成数据快速演示（全量）
  python main.py --demo --sample 200      # 只跑200笔
  python main.py --data synthetic --mode synthetic
  python main.py --data private   --mode private
"""
import sys
import os
import json
import argparse
import time
from datetime import datetime
from pathlib import Path

# 确保项目根目录在 path 中
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).parent / "baselines"))

import numpy as np
import pandas as pd

from pipeline.step1_data_loader import DataLoader
from pipeline.step2_isolation_forest import IsolationForestDetector
from pipeline.step3_context_builder import ContextBuilder
from pipeline.step4_llm_detector import LLMAuditDetector
from pipeline.step5_evaluator import AuditEvaluator
from baselines.jet_baseline import JETBaseline
from config import (SYNTHETIC_N_POSTINGS, HIGH_CASH_PERCENTILE, TOP_N_PERCENTILE,
                    IF_CONTAMINATION)


BANNER = """
════════════════════════════════════════════════
  AuditCopilot 欺诈检测系统（DeepSeek 驱动）
  复现论文：AuditCopilot (arxiv 2512.02726)
  数据集：{dataset_name} | 规模：{n_postings} posting_ids
════════════════════════════════════════════════
"""


def ensure_synthetic_data(filepath: str):
    """如果合成数据不存在，自动生成。"""
    if not Path(filepath).exists():
        print("  [自动生成] 合成数据集不存在，正在生成...")
        sys.path.insert(0, str(Path(__file__).parent / "data"))
        from data.generate_synthetic import generate
        generate()


def run_pipeline(data_path: str, mode: str, sample: int = None) -> dict:
    """
    完整运行三层检测流水线，返回评估结果字典。
    """
    start_time = time.time()

    # ─── 第一步：数据加载 ─────────────────────────────────
    print("\n[第1步] 加载数据...")
    loader = DataLoader()
    raw_df = loader.load(data_path)
    agg_df = loader.aggregate_by_posting(raw_df)
    posting_groups = loader.group_by_posting(raw_df)

    if sample and sample < len(agg_df):
        # 先随机采样，确保至少包含部分异常样本
        agg_df = agg_df.sample(min(sample, len(agg_df)), random_state=42)
        n_anomaly_sampled = int((agg_df["label"] == 1).sum())
        print(f"  [采样] 仅运行 {len(agg_df)} 笔（含 {n_anomaly_sampled} 条标注异常）")

    n_postings = len(agg_df)
    dataset_name = Path(data_path).stem
    print(BANNER.format(dataset_name=dataset_name, n_postings=n_postings), end="")

    # ─── 第二步：Isolation Forest 预筛 ───────────────────
    print("\n[第2步] Isolation Forest 预筛...")
    ifd = IsolationForestDetector(contamination=IF_CONTAMINATION)
    agg_df = ifd.fit_predict(agg_df)
    if_summary = ifd.get_summary(agg_df)

    # ─── 第三步：构建统计上下文 ───────────────────────────
    print("\n[第3步] 构建统计上下文...")
    cb = ContextBuilder()
    global_stats = cb.build_global_stats(raw_df, if_summary)
    print(f"  ✓ 金额均值：¥{global_stats['amount_mean']:,.0f} | "
          f"95百分位：¥{global_stats['amount_q95']:,.0f} | "
          f"用户数：{global_stats['total_users']}")

    # 计算 JET flags（合成模式需要）
    jet_flags_map = None
    if mode == "synthetic":
        high_cash_thr = float(np.percentile(agg_df["amount"].dropna(), HIGH_CASH_PERCENTILE))
        user_counts = agg_df.groupby("user_id").size()
        top_n_thr = float(np.percentile(user_counts, TOP_N_PERCENTILE))
        jet_flags_map = {}
        for _, row in agg_df.iterrows():
            pid = str(row["posting_id"])
            jet_flags_map[pid] = cb.compute_jet_flags(
                row.to_dict(), agg_df, high_cash_thr, top_n_thr
            )

    # ─── 第四步：LLM 分析 ─────────────────────────────────
    print(f"\n[第4步] LLM 分析（DeepSeek，共{n_postings}笔）...")
    print("  注意：每笔约0.2s延迟，全量运行需较长时间...")
    detector = LLMAuditDetector()
    llm_results = detector.analyze_batch(
        agg_df=agg_df,
        posting_groups=posting_groups,
        global_stats=global_stats,
        context_builder=cb,
        jet_flags_map=jet_flags_map,
        mode=mode
    )
    print(f"  ✓ LLM 分析完成，共 {len(llm_results)} 条结果")

    # ─── 第五步：评估 ─────────────────────────────────────
    print("\n[第5步] 评估结果...")
    evaluator = AuditEvaluator()

    # 只评估有标注的样本
    labeled = [(r["label"], r["anomaly"]) for r in llm_results if r["label"] != -1]
    if not labeled:
        print("  [警告] 无标注数据，跳过评估。")
        y_true, y_pred_llm = [], []
        method_results = {}
    else:
        y_true = [l[0] for l in labeled]
        y_pred_llm = [l[1] for l in labeled]

        # LLM 评估
        llm_metrics = evaluator.evaluate(y_true, y_pred_llm, "DeepSeek (AuditCopilot)")

        # JET 基线评估
        jet = JETBaseline()
        labeled_agg = agg_df[agg_df["label"] != -1].copy()
        y_pred_jet = jet.predict(labeled_agg)
        jet_metrics = evaluator.evaluate(y_true, y_pred_jet, "JET 规则基线")

        # IF 基线评估
        y_pred_if = [int(r["if_anomaly"]) for r in llm_results if r["label"] != -1]
        if_metrics = evaluator.evaluate(y_true, y_pred_if, "Isolation Forest")

        method_results = {
            "DeepSeek (AuditCopilot)": llm_metrics,
            "Isolation Forest": if_metrics,
            "JET 规则基线": jet_metrics,
        }

    elapsed = time.time() - start_time

    return {
        "method_results": method_results,
        "llm_results": llm_results,
        "global_stats": global_stats,
        "elapsed_seconds": elapsed,
        "n_postings": n_postings,
        "evaluator": evaluator
    }


def save_outputs(pipeline_output: dict, dataset_name: str):
    """保存 JSON 结果和 Markdown 报告。"""
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("E:/claude/auditcopilot/outputs")
    out_dir.mkdir(exist_ok=True)

    # 保存 JSON
    json_path = out_dir / f"results_{date_str}.json"
    json_data = []
    for r in pipeline_output["llm_results"]:
        json_data.append({
            "posting_id": r.get("posting_id"),
            "anomaly": r.get("anomaly"),
            "confidence": r.get("confidence"),
            "explanation": r.get("explanation"),
            "if_score": r.get("if_score"),
            "if_anomaly": r.get("if_anomaly"),
            "label": r.get("label"),
            "parse_error": r.get("parse_error", False)
        })
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    # 生成 Markdown 报告
    evaluator: AuditEvaluator = pipeline_output["evaluator"]
    results = pipeline_output["llm_results"]
    stats = pipeline_output["global_stats"]
    method_results = pipeline_output["method_results"]

    n_detected = sum(1 for r in results if r.get("anomaly") == 1)
    parse_errors = sum(1 for r in results if r.get("parse_error"))

    md_lines = [
        f"# AuditCopilot 审计报告",
        f"",
        f"**生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**数据集**：{dataset_name}  ",
        f"**分析规模**：{pipeline_output['n_postings']} 个 posting_ids  ",
        f"**耗时**：{pipeline_output['elapsed_seconds']/60:.1f} 分钟  ",
        f"**LLM 解析错误**：{parse_errors} 条  ",
        f"",
        f"## 数据集统计",
        f"",
        f"| 指标 | 数值 |",
        f"|------|------|",
        f"| 总交易数 | {stats['total_transactions']:,} |",
        f"| 金额均值 | ¥{stats['amount_mean']:,.2f} |",
        f"| 金额中位数 | ¥{stats['amount_median']:,.2f} |",
        f"| 95百分位 | ¥{stats['amount_q95']:,.2f} |",
        f"| 99百分位 | ¥{stats['amount_q99']:,.2f} |",
        f"| 用户数 | {stats['total_users']} |",
        f"| 科目数 | {stats['total_accounts']} |",
        f"| IF检测异常数 | {stats['total_if_anomalies']}（{stats['if_anomaly_rate']}）|",
        f"",
        f"## 检测汇总",
        f"",
        f"- LLM 检测到异常：**{n_detected}** 笔",
        f"",
    ]

    if method_results:
        md_lines += [
            "## 方法对比（复现论文 Table 1）",
            "",
            evaluator.compare_all_methods(method_results),
            ""
        ]

    # Top 10 高危交易
    top_risks = evaluator.get_top_risks(results, n=10)
    if top_risks:
        md_lines += ["## Top 10 高危交易", ""]
        for i, r in enumerate(top_risks, 1):
            md_lines += [
                f"### {i}. posting_id: {r['posting_id']}",
                f"- **异常判定**：{'是' if r['anomaly'] else '否'}",
                f"- **置信度**：{r.get('confidence', 'N/A')}",
                f"- **IF分数**：{r.get('if_score', 0.0):.4f}",
                f"- **解释**：{r.get('explanation', '')}",
                ""
            ]

    # 误报/漏检分析
    if any(r["label"] != -1 for r in results):
        md_lines += [
            "## 误报分析（FP）",
            "",
            evaluator.analyze_false_positives(results),
            "",
            "## 漏检分析（FN）",
            "",
            evaluator.analyze_false_negatives(results),
            ""
        ]

    md_path = out_dir / f"audit_report_{date_str}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return json_path, md_path


def print_results(pipeline_output: dict):
    """打印最终对比表格。"""
    method_results = pipeline_output["method_results"]
    evaluator: AuditEvaluator = pipeline_output["evaluator"]

    print("\n" + "═" * 64)
    print("检测结果对比（复现论文 Table 1）")
    print("═" * 64)

    if method_results:
        print(evaluator.compare_all_methods(method_results))
    else:
        print("（无标注数据，跳过定量评估）")

    # 打印 LLM 检测摘要
    results = pipeline_output["llm_results"]
    n_detected = sum(1 for r in results if r.get("anomaly") == 1)
    parse_errors = sum(1 for r in results if r.get("parse_error"))
    print(f"\nLLM 检测摘要：")
    print(f"  总计：{len(results)} 笔")
    print(f"  检测为异常：{n_detected} 笔")
    print(f"  解析错误：{parse_errors} 笔")
    print("═" * 64)


def main():
    parser = argparse.ArgumentParser(description="AuditCopilot 欺诈检测系统")
    parser.add_argument("--demo", action="store_true", help="使用内置合成数据快速演示")
    parser.add_argument("--data", choices=["synthetic", "private"], default="synthetic",
                        help="数据集类型")
    parser.add_argument("--mode", choices=["synthetic", "private"], default="synthetic",
                        help="LLM Prompt 模式")
    parser.add_argument("--sample", type=int, default=None,
                        help="只运行前N笔（成本控制）")
    args = parser.parse_args()

    base_dir = Path("E:/claude/auditcopilot")

    if args.demo:
        data_path = str(base_dir / "data" / "synthetic_je.csv")
        mode = "synthetic"
        dataset_name = "合成日记账"
    elif args.data == "synthetic":
        data_path = str(base_dir / "data" / "synthetic_je.csv")
        mode = args.mode
        dataset_name = "合成日记账"
    else:
        data_path = str(base_dir / "data" / "mock_private_je.csv")
        mode = args.mode
        dataset_name = "模拟真实数据"

    ensure_synthetic_data(data_path)

    print(f"\n>>> 运行模式：data={args.data or 'synthetic'}，mode={mode}，"
          f"sample={args.sample or '全量'}")

    pipeline_output = run_pipeline(data_path, mode, sample=args.sample)
    print_results(pipeline_output)

    json_path, md_path = save_outputs(pipeline_output, dataset_name)
    print(f"\n报告已保存：{md_path}")
    print(f"结果明细：{json_path}")


if __name__ == "__main__":
    main()
