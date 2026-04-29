"""
AuditCopilot Streamlit 可视化仪表盘
运行：streamlit run dashboard.py
"""
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# 项目路径
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "pipeline"))
sys.path.insert(0, str(BASE_DIR / "baselines"))

# ─── 页面配置 ─────────────────────────────────────────────
st.set_page_config(
    page_title="AuditCopilot 欺诈检测",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── 样式 ─────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #1e2130;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
    border-left: 4px solid #4c78a8;
}
.metric-card.red { border-left-color: #e45756; }
.metric-card.green { border-left-color: #54a24b; }
.metric-card.orange { border-left-color: #f58518; }
.metric-val { font-size: 2rem; font-weight: 700; }
.metric-label { font-size: 0.8rem; color: #aaa; margin-top: 4px; }
.anomaly-card {
    background: #2a1f1f;
    border: 1px solid #e45756;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
}
.normal-card {
    background: #1a2a1a;
    border: 1px solid #54a24b;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
}
</style>
""", unsafe_allow_html=True)


# ─── 辅助函数 ──────────────────────────────────────────────
@st.cache_data
def load_results(json_path: str) -> pd.DataFrame:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    return df


def load_raw_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path, dtype={"posting_id": str})


def get_result_files() -> list:
    out_dir = BASE_DIR / "outputs"
    files = sorted(out_dir.glob("results_*.json"), reverse=True)
    return files


def paper_comparison_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"方法": "JET 规则基线 (论文)", "Precision": 0.53, "Recall": 0.90, "F1": 0.50,
         "TP": 50, "FP": 942, "FN": 0, "TN": 4008},
        {"方法": "论文最优 (Mistral-8B)", "Precision": 0.90, "Recall": 0.98, "F1": 0.94,
         "TP": 48, "FP": 12, "FN": 2, "TN": 4938},
    ])


# ─── 侧边栏 ───────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/audit.png", width=60)
st.sidebar.title("AuditCopilot")
st.sidebar.caption("基于 LLM 的日记账欺诈检测\n复现 arxiv 2512.02726")
st.sidebar.divider()

# 选择结果文件
result_files = get_result_files()

if not result_files:
    st.sidebar.warning("尚无分析结果。请先运行检测。")
    selected_file = None
else:
    file_labels = [f.stem.replace("results_", "") for f in result_files]
    sel_idx = st.sidebar.selectbox(
        "选择结果文件", range(len(result_files)),
        format_func=lambda i: file_labels[i]
    )
    selected_file = result_files[sel_idx]

st.sidebar.divider()

# 运行新分析
st.sidebar.subheader("运行新分析")
sample_size = st.sidebar.number_input(
    "采样数量（0=全量）", min_value=0, max_value=5000, value=50, step=10
)
mode = st.sidebar.selectbox("Prompt 模式", ["synthetic", "private"])

if st.sidebar.button("▶ 开始检测", type="primary", use_container_width=True):
    sample_arg = f"--sample {sample_size}" if sample_size > 0 else ""
    cmd = f'python -X utf8 main.py --demo {sample_arg}'
    st.sidebar.info(f"正在运行：{cmd}")
    with st.spinner("检测中，请稍候..."):
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            cwd=str(BASE_DIR), encoding="utf-8", errors="replace"
        )
    if result.returncode == 0:
        st.sidebar.success("✓ 完成！请刷新页面查看新结果。")
        st.rerun()
    else:
        st.sidebar.error("运行失败，查看错误信息：")
        st.sidebar.code(result.stderr[-1000:])

st.sidebar.divider()
st.sidebar.caption(f"论文：AuditCopilot (DFKI, 2024)\nLLM：DeepSeek-Chat\n今日：{datetime.now().strftime('%Y-%m-%d')}")


# ─── 主内容 ───────────────────────────────────────────────
st.title("🔍 AuditCopilot — 日记账欺诈检测仪表盘")
st.caption("复现论文 arxiv 2512.02726 | 三层架构：Isolation Forest + 统计上下文 + LLM 判断")

if selected_file is None:
    st.info("左侧点击「开始检测」运行分析，或等待已有结果出现。")
    st.stop()

# 加载数据
df = load_results(str(selected_file))
has_labels = df["label"].nunique() > 1 and -1 not in df["label"].unique()

# ─── Tab 布局 ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 概览", "🚨 异常明细", "📈 可视化分析", "🏆 方法对比"])


# ══════════════════════════════════════════════════════════
# Tab 1：概览
# ══════════════════════════════════════════════════════════
with tab1:
    n_total = len(df)
    n_anomaly = int((df["anomaly"] == 1).sum())
    n_normal = n_total - n_anomaly
    n_parse_err = int(df.get("parse_error", pd.Series([False]*n_total)).sum())
    n_if_anomaly = int((df["if_anomaly"] == 1).sum()) if "if_anomaly" in df.columns else 0

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("总 Posting 数", f"{n_total:,}")
    with col2:
        st.metric("LLM 判定异常", f"{n_anomaly}", delta=f"{n_anomaly/n_total*100:.1f}%",
                  delta_color="inverse")
    with col3:
        st.metric("LLM 判定正常", f"{n_normal}")
    with col4:
        st.metric("IF 预筛异常", f"{n_if_anomaly}")
    with col5:
        st.metric("LLM 解析错误", f"{n_parse_err}",
                  delta="需关注" if n_parse_err > 0 else "正常", delta_color="inverse")

    st.divider()

    if has_labels:
        from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
        y_true = df["label"].tolist()
        y_pred = df["anomaly"].tolist()
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()

        st.subheader("检测性能（本次运行）")
        c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
        c1.metric("Precision", f"{prec:.3f}")
        c2.metric("Recall",    f"{rec:.3f}")
        c3.metric("F1",        f"{f1:.3f}")
        c4.metric("TP", int(tp))
        c5.metric("FP", int(fp), delta=f"-{942-int(fp)} vs JET" if fp < 942 else None)
        c6.metric("FN", int(fn))
        c7.metric("TN", int(tn))

        # 混淆矩阵
        st.subheader("混淆矩阵")
        cm_data = [[int(tn), int(fp)], [int(fn), int(tp)]]
        fig_cm = px.imshow(
            cm_data,
            labels=dict(x="预测", y="实际", color="数量"),
            x=["预测正常", "预测异常"],
            y=["实际正常", "实际异常"],
            color_continuous_scale="Blues",
            text_auto=True,
            aspect="auto"
        )
        fig_cm.update_traces(textfont_size=20)
        fig_cm.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.info("数据集无标注（label=-1），跳过定量评估。")

    st.subheader("Top 10 高危交易")
    top_risk = df[df["anomaly"] == 1].sort_values(
        "confidence", ascending=False
    ).head(10)[["posting_id", "confidence", "if_score", "if_anomaly", "explanation"]]
    top_risk.columns = ["Posting ID", "置信度", "IF分数", "IF异常", "LLM解释"]
    st.dataframe(top_risk, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════
# Tab 2：异常明细
# ══════════════════════════════════════════════════════════
with tab2:
    st.subheader("异常交易详情")

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        filter_anomaly = st.selectbox("筛选类型", ["全部", "仅异常", "仅正常"])
    with col_f2:
        conf_threshold = st.slider("最低置信度", 0.0, 1.0, 0.0, 0.05)
    with col_f3:
        if_filter = st.selectbox("IF 状态", ["全部", "IF异常", "IF正常"])

    filtered = df.copy()
    if filter_anomaly == "仅异常":
        filtered = filtered[filtered["anomaly"] == 1]
    elif filter_anomaly == "仅正常":
        filtered = filtered[filtered["anomaly"] == 0]
    if conf_threshold > 0:
        filtered = filtered[filtered["confidence"] >= conf_threshold]
    if if_filter == "IF异常" and "if_anomaly" in filtered.columns:
        filtered = filtered[filtered["if_anomaly"] == 1]
    elif if_filter == "IF正常" and "if_anomaly" in filtered.columns:
        filtered = filtered[filtered["if_anomaly"] == 0]

    st.caption(f"显示 {len(filtered)} / {len(df)} 条")

    for _, row in filtered.iterrows():
        is_anomaly = row["anomaly"] == 1
        label_true = int(row.get("label", -1))
        card_class = "anomaly-card" if is_anomaly else "normal-card"
        icon = "🚨" if is_anomaly else "✅"

        # 判断 TP/FP/FN/TN
        if label_true != -1:
            if is_anomaly and label_true == 1:   tag = "🟢 TP"
            elif is_anomaly and label_true == 0: tag = "🔴 FP（误报）"
            elif not is_anomaly and label_true == 1: tag = "🟡 FN（漏检）"
            else: tag = "⚪ TN"
            tag_str = f" | {tag}"
        else:
            tag_str = ""

        with st.expander(
            f"{icon} {row['posting_id']}  |  置信度 {row.get('confidence', 'N/A')}  |  IF分数 {row.get('if_score', 0):.4f}{tag_str}",
            expanded=False
        ):
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**判定结果**：{'🚨 异常' if is_anomaly else '✅ 正常'}")
            c2.markdown(f"**置信度**：`{row.get('confidence', 'N/A')}`")
            c3.markdown(f"**IF 分数**：`{row.get('if_score', 0):.4f}`")

            st.markdown(f"**LLM 解释：**\n> {row.get('explanation', '无')}")

            if row.get("parse_error"):
                st.warning("⚠️ JSON 解析失败，结果为默认值")


# ══════════════════════════════════════════════════════════
# Tab 3：可视化分析
# ══════════════════════════════════════════════════════════
with tab3:
    st.subheader("可视化分析")

    col_l, col_r = st.columns(2)

    # 置信度分布
    with col_l:
        st.markdown("**置信度分布**")
        fig_conf = px.histogram(
            df, x="confidence", color=df["anomaly"].map({1:"异常", 0:"正常"}),
            nbins=20, barmode="overlay",
            color_discrete_map={"异常": "#e45756", "正常": "#54a24b"},
            labels={"confidence": "置信度", "color": "类型"}
        )
        fig_conf.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                               legend_title="")
        st.plotly_chart(fig_conf, use_container_width=True)

    # IF 分数分布
    with col_r:
        st.markdown("**Isolation Forest 分数分布**")
        if "if_score" in df.columns:
            fig_if = px.histogram(
                df, x="if_score", color=df["anomaly"].map({1:"LLM判异常", 0:"LLM判正常"}),
                nbins=30, barmode="overlay",
                color_discrete_map={"LLM判异常": "#e45756", "LLM判正常": "#4c78a8"},
                labels={"if_score": "IF 分数（越小越异常）", "color": "LLM判断"}
            )
            fig_if.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                                 legend_title="")
            st.plotly_chart(fig_if, use_container_width=True)

    # IF 分数 vs 置信度 散点图
    st.markdown("**IF 分数 vs LLM 置信度（气泡图）**")
    if "if_score" in df.columns:
        scatter_df = df.copy()
        scatter_df["类型"] = scatter_df["anomaly"].map({1:"异常", 0:"正常"})
        if has_labels:
            def classify(row):
                if row["anomaly"]==1 and row["label"]==1: return "TP"
                if row["anomaly"]==1 and row["label"]==0: return "FP"
                if row["anomaly"]==0 and row["label"]==1: return "FN"
                return "TN"
            scatter_df["分类"] = scatter_df.apply(classify, axis=1)
            color_col = "分类"
            color_map = {"TP":"#54a24b","FP":"#e45756","FN":"#f58518","TN":"#4c78a8"}
        else:
            color_col = "类型"
            color_map = {"异常":"#e45756","正常":"#4c78a8"}

        fig_scatter = px.scatter(
            scatter_df, x="if_score", y="confidence",
            color=color_col, color_discrete_map=color_map,
            hover_data=["posting_id", "explanation"],
            labels={"if_score": "IF 分数", "confidence": "LLM 置信度"},
            opacity=0.75
        )
        fig_scatter.add_vline(x=scatter_df["if_score"].quantile(0.05),
                              line_dash="dash", line_color="gray",
                              annotation_text="IF 5% 分位（高危区）")
        fig_scatter.update_layout(height=420, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig_scatter, use_container_width=True)

    # 异常 vs 正常 饼图
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("**LLM 判定比例**")
        pie_df = df["anomaly"].value_counts().reset_index()
        pie_df.columns = ["结果", "数量"]
        pie_df["结果"] = pie_df["结果"].map({1:"异常", 0:"正常"})
        fig_pie = px.pie(pie_df, values="数量", names="结果",
                         color_discrete_map={"异常":"#e45756","正常":"#54a24b"},
                         hole=0.4)
        fig_pie.update_layout(height=280, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_p2:
        if has_labels:
            st.markdown("**TP / FP / FN / TN 分布**")
            def classify2(row):
                if row["anomaly"]==1 and row["label"]==1: return "TP"
                if row["anomaly"]==1 and row["label"]==0: return "FP"
                if row["anomaly"]==0 and row["label"]==1: return "FN"
                return "TN"
            df["_cls"] = df.apply(classify2, axis=1)
            cls_counts = df["_cls"].value_counts().reset_index()
            cls_counts.columns = ["类别", "数量"]
            fig_cls = px.bar(cls_counts, x="类别", y="数量",
                             color="类别",
                             color_discrete_map={"TP":"#54a24b","FP":"#e45756",
                                                 "FN":"#f58518","TN":"#4c78a8"})
            fig_cls.update_layout(height=280, margin=dict(l=0,r=0,t=10,b=0),
                                  showlegend=False)
            st.plotly_chart(fig_cls, use_container_width=True)


# ══════════════════════════════════════════════════════════
# Tab 4：方法对比
# ══════════════════════════════════════════════════════════
with tab4:
    st.subheader("方法对比（复现论文 Table 1）")

    # 构建对比数据
    rows = []
    if has_labels:
        from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
        y_true = df["label"].tolist()
        y_pred_llm = df["anomaly"].tolist()
        prec = precision_score(y_true, y_pred_llm, zero_division=0)
        rec  = recall_score(y_true, y_pred_llm, zero_division=0)
        f1v  = f1_score(y_true, y_pred_llm, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_llm, labels=[0,1]).ravel()
        rows.append({"方法": "⭐ DeepSeek (AuditCopilot)",
                     "Precision": round(prec,3), "Recall": round(rec,3), "F1": round(f1v,3),
                     "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})

        if "if_anomaly" in df.columns:
            y_pred_if = df["if_anomaly"].tolist()
            prec2 = precision_score(y_true, y_pred_if, zero_division=0)
            rec2  = recall_score(y_true, y_pred_if, zero_division=0)
            f1v2  = f1_score(y_true, y_pred_if, zero_division=0)
            tn2, fp2, fn2, tp2 = confusion_matrix(y_true, y_pred_if, labels=[0,1]).ravel()
            rows.append({"方法": "Isolation Forest",
                         "Precision": round(prec2,3), "Recall": round(rec2,3), "F1": round(f1v2,3),
                         "TP": int(tp2), "FP": int(fp2), "FN": int(fn2), "TN": int(tn2)})

    rows += [
        {"方法": "JET 规则基线 (论文)", "Precision": 0.53, "Recall": 0.90, "F1": 0.50,
         "TP": 50, "FP": 942, "FN": 0, "TN": 4008},
        {"方法": "论文最优 (Mistral-8B)", "Precision": 0.90, "Recall": 0.98, "F1": 0.94,
         "TP": 48, "FP": 12, "FN": 2, "TN": 4938},
    ]

    cmp_df = pd.DataFrame(rows)
    st.dataframe(
        cmp_df.style.highlight_max(subset=["Precision","Recall","F1"], color="#1a3a1a")
                    .highlight_min(subset=["FP"], color="#1a3a1a")
                    .format({"Precision":"{:.3f}","Recall":"{:.3f}","F1":"{:.3f}"}),
        use_container_width=True, hide_index=True
    )

    # F1 对比柱状图
    st.markdown("**F1 分数对比**")
    fig_bar = px.bar(
        cmp_df, x="方法", y="F1", color="方法",
        text="F1",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig_bar.update_layout(height=350, showlegend=False,
                          margin=dict(l=0,r=0,t=10,b=0),
                          yaxis_range=[0, 1.1])
    st.plotly_chart(fig_bar, use_container_width=True)

    # FP 对比（对数轴）
    st.markdown("**误报数（FP）对比（对数轴）**")
    fig_fp = px.bar(
        cmp_df, x="方法", y="FP", color="方法",
        text="FP", log_y=True,
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_fp.update_traces(texttemplate="%{text}", textposition="outside")
    fig_fp.update_layout(height=350, showlegend=False,
                         margin=dict(l=0,r=0,t=10,b=0))
    st.plotly_chart(fig_fp, use_container_width=True)

    st.info("💡 AuditCopilot 的核心价值：在保持高 Recall 的同时，将 FP 从 942（JET）大幅降低，"
            "减少审计师需要人工复核的数量。")
