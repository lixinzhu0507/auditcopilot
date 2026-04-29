"""
第五步：评估与对比
完整复现论文 Table 1 的评估体系。
"""
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


class AuditEvaluator:
    def evaluate(self, y_true: list, y_pred: list, method_name: str) -> dict:
        """
        计算 Precision / Recall / F1 / TP / FP / FN / TN。
        """
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        return {
            "method": method_name,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn)
        }

    def compare_all_methods(self, results: dict) -> str:
        """
        生成对比表格（Markdown 格式），对应论文 Table 1。
        results: {"方法名": metrics_dict, ...}
        """
        header = "| 方法 | Precision | Recall | F1 | TP | FP | FN | TN |"
        separator = "|------|-----------|--------|----|----|----|----|-----|"
        rows = [header, separator]

        # 论文基准数据（只添加实际结果中未包含的方法）
        paper_baselines = {
            "JET 规则基线 (论文)": {"precision": 0.53, "recall": 0.90, "f1": 0.50,
                                     "TP": 50, "FP": 942, "FN": 0, "TN": 4008},
            "论文最优 (Mistral-8B)": {"precision": 0.90, "recall": 0.98, "f1": 0.94,
                                       "TP": 48, "FP": 12, "FN": 2, "TN": 4938},
        }

        all_results = {}
        all_results.update(results)
        # 只加论文数据中未被实际运行覆盖的条目
        for k, v in paper_baselines.items():
            if k not in all_results:
                all_results[k] = v

        # 优先显示实际运行结果，再显示论文基准
        order = list(results.keys()) + [k for k in paper_baselines if k not in results]

        for method in order:
            m = all_results[method]
            is_actual = method in results
            marker = " ← 实际结果" if is_actual else ""
            row = (f"| {method}{marker} | {m['precision']:.2f} | {m['recall']:.2f} | "
                   f"{m['f1']:.2f} | {m['TP']} | {m['FP']} | {m['FN']} | {m['TN']} |")
            rows.append(row)

        return "\n".join(rows)

    def analyze_false_positives(self, results: list) -> str:
        """分析误报案例（正常被判为异常）。"""
        fp_cases = [r for r in results
                    if r.get("label") == 0 and r.get("anomaly") == 1]
        if not fp_cases:
            return "无误报案例。"

        lines = [f"误报总数：{len(fp_cases)} 条\n\nTop 5 误报案例："]
        for i, case in enumerate(fp_cases[:5], 1):
            lines.append(
                f"\n[误报 {i}] posting_id={case['posting_id']}\n"
                f"  置信度：{case.get('confidence', 'N/A')}\n"
                f"  IF状态：{case.get('if_anomaly', 'N/A')}\n"
                f"  解释：{case.get('explanation', '')[:200]}"
            )
        return "\n".join(lines)

    def analyze_false_negatives(self, results: list) -> str:
        """分析漏检案例（异常被判为正常）。"""
        fn_cases = [r for r in results
                    if r.get("label") == 1 and r.get("anomaly") == 0]
        if not fn_cases:
            return "无漏检案例。"

        lines = [f"漏检总数：{len(fn_cases)} 条\n\nTop 5 漏检案例："]
        for i, case in enumerate(fn_cases[:5], 1):
            lines.append(
                f"\n[漏检 {i}] posting_id={case['posting_id']}\n"
                f"  IF分数：{case.get('if_score', 'N/A'):.4f}\n"
                f"  解释：{case.get('explanation', '')[:200]}"
            )
        return "\n".join(lines)

    def get_top_risks(self, results: list, n: int = 10) -> list:
        """
        返回 Top N 高危交易（按 confidence + IF 分数联合排序）。
        """
        anomalies = [r for r in results if r.get("anomaly") == 1]
        # 综合评分：LLM 置信度高 + IF 分数低（越小越异常）
        anomalies.sort(
            key=lambda x: (x.get("confidence", 0), -x.get("if_score", 0)),
            reverse=True
        )
        return anomalies[:n]
