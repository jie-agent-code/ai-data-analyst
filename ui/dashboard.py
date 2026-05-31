"""
Streamlit 可视化仪表盘 — AI 工作流框架的数据分析入口

启动方式: streamlit run ui/dashboard.py
"""

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import streamlit as st
from agent.core.pipelines.data_pipeline import DataPipeline
from agent.core.pipelines.report_pipeline import ReportPipeline

# ==================== 页面配置 ====================

st.set_page_config(
    page_title="AI Agent 工作流仪表盘",
    page_icon="📊",
    layout="wide",
)

st.title("📊 AI Agent 工作流仪表盘")
st.caption("数据分析 · 报告生成 · 可视化")

# ==================== 侧边栏 ====================

with st.sidebar:
    st.header("⚙️ 操作面板")

    # 文件上传
    uploaded_file = st.file_uploader(
        "📁 上传数据文件",
        type=["csv", "xlsx", "xls"],
        help="支持 CSV 和 Excel 文件",
    )

    analysis_type = st.selectbox(
        "📋 分析类型",
        ["full", "basic", "outliers"],
        format_func=lambda x: {"full": "完整分析", "basic": "基础统计", "outliers": "异常检测"}[x],
    )

    st.divider()

    report_format = st.selectbox(
        "📄 导出报告格式",
        ["pdf", "docx"],
        format_func=lambda x: {"pdf": "PDF 文档", "docx": "Word 文档"}[x],
    )

    st.divider()
    st.markdown("**启动命令**")
    st.code("streamlit run ui/dashboard.py", language="bash")

# ==================== 主区域 ====================

if uploaded_file is None:
    st.info("👈 请先在左侧上传 CSV 或 Excel 文件开始分析", icon="ℹ️")

    with st.expander("📖 使用说明", expanded=True):
        st.markdown("""
        ### 如何使用本仪表盘？
        
        1. **上传文件** — 在左侧上传 CSV 或 Excel 文件
        2. **选择分析类型** — 基础统计 / 异常检测 / 完整分析
        3. **查看结果** — 自动展示统计信息和图表
        4. **导出报告** — 一键生成 PDF 或 Word 文档
        
        ### 支持的文件格式
        - `.csv` — 逗号分隔值
        - `.xlsx` / `.xls` — Excel 文件
        """)

else:
    # 保存上传文件
    workspace = Path("./workspace")
    workspace.mkdir(parents=True, exist_ok=True)
    file_path = workspace / uploaded_file.name
    file_path.write_bytes(uploaded_file.getvalue())

    st.success(f"✅ 文件已加载: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

    # 数据分析
    with st.spinner("正在分析数据..."):
        pipeline = DataPipeline()
        try:
            result = pipeline.analyze(str(file_path), analysis_type)
        except ImportError as e:
            st.error(f"缺少依赖: {e}\n\n请运行: `pip install pandas openpyxl`")
            st.stop()
        except Exception as e:
            st.error(f"分析失败: {e}")
            st.stop()

    # ==================== 结果展示 ====================

    tab1, tab2, tab3 = st.tabs(["📋 统计概览", "📊 图表", "📄 导出报告"])

    with tab1:
        st.subheader("数据概况")

        shape = result.get("shape", {})
        col1, col2, col3 = st.columns(3)
        col1.metric("行数", shape.get("rows", 0))
        col2.metric("列数", shape.get("columns", 0))
        col3.metric("缺失值", sum(
            s.get("missing", 0) for s in result.get("statistics", {}).values()
        ))

        # 列信息
        st.markdown("### 列信息")
        col_data = []
        for c in result.get("columns", []):
            dtype_str = result.get("dtypes", {}).get(c, "unknown")
            col_data.append({"列名": c, "类型": dtype_str})
        if col_data:
            st.dataframe(col_data, use_container_width=True)

        # 统计信息
        stats = result.get("statistics", {})
        if stats:
            st.markdown("### 数值列统计")
            stats_data = []
            for col_name, s in stats.items():
                stats_data.append({
                    "列名": col_name,
                    "均值": s.get("mean"),
                    "中位数": s.get("median"),
                    "标准差": s.get("std"),
                    "最小值": s.get("min"),
                    "最大值": s.get("max"),
                    "缺失值": s.get("missing", 0),
                })
            st.dataframe(stats_data, use_container_width=True)

        # 异常值
        outliers = result.get("outliers", {})
        if outliers:
            st.markdown("### ⚠️ 异常值检测")
            for col_name, info in outliers.items():
                st.warning(
                    f"**{col_name}**: {info.get('count', 0)} 个异常值 "
                    f"({info.get('percentage', 0)}%)"
                )

        # 相关性
        corrs = result.get("correlations", [])
        if corrs:
            st.markdown("### 🔗 相关性分析 (Top 5)")
            corr_data = [{"列 A": c["col_a"], "列 B": c["col_b"], "相关系数": c["correlation"]} for c in corrs]
            st.dataframe(corr_data, use_container_width=True)

    with tab2:
        charts = result.get("charts", [])
        if charts:
            st.subheader("自动生成的图表")
            for chart_path in charts:
                p = Path(chart_path)
                if p.exists():
                    st.image(str(p), caption=p.name)
        else:
            st.info("当前数据未生成图表（可能需要更多数值列）")

    with tab3:
        st.subheader("📄 导出分析报告")

        report_title = st.text_input("报告标题", f"数据分析报告 - {uploaded_file.name}")
        report_note = st.text_area("备注（可选）", "")

        if st.button("🚀 生成报告", type="primary"):
            sections = [
                {
                    "heading": "数据概况",
                    "body": (
                        f"文件名: {uploaded_file.name}\n"
                        f"行数: {shape.get('rows', 0)}\n"
                        f"列数: {shape.get('columns', 0)}\n"
                        f"分析类型: {analysis_type}"
                    ),
                },
            ]

            # 统计章节
            if stats:
                stat_lines = []
                for col_name, s in stats.items():
                    stat_lines.append(
                        f"{col_name}: 均值={s.get('mean')}, "
                        f"中位数={s.get('median')}, "
                        f"标准差={s.get('std')}, "
                        f"范围=[{s.get('min')}, {s.get('max')}]"
                    )
                sections.append({"heading": "数值列统计", "body": "\n".join(stat_lines)})

            # 异常值章节
            if outliers:
                out_lines = []
                for col_name, info in outliers.items():
                    out_lines.append(
                        f"{col_name}: {info.get('count', 0)} 个异常值 "
                        f"({info.get('percentage', 0)}%), "
                        f"正常范围 {info.get('range', 'N/A')}"
                    )
                sections.append({"heading": "异常值检测", "body": "\n".join(out_lines)})

            if report_note:
                sections.append({"heading": "备注", "body": report_note})

            with st.spinner(f"正在生成 {report_format.upper()} 报告..."):
                report = ReportPipeline()
                try:
                    charts_for_report = result.get("charts", [])
                    if report_format == "pdf":
                        output = report.generate_pdf(report_title, sections, charts_for_report)
                    else:
                        output = report.generate_docx(report_title, sections, charts_for_report)

                    st.success(f"✅ 报告已生成: `{output}`")

                    # 提供下载
                    with open(output, "rb") as f:
                        st.download_button(
                            "📥 下载报告",
                            f.read(),
                            file_name=Path(output).name,
                        )
                except ImportError as e:
                    st.error(f"缺少依赖: {e}")
                except Exception as e:
                    st.error(f"报告生成失败: {e}")


def run_dashboard():
    """通过 pip 入口点启动仪表盘"""
    import sys
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__]
    stcli.main()
