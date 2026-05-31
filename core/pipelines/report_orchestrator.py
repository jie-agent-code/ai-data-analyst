"""
报告编排器：自动将分析结果编排为专业 PDF / Word 报告。

连接 DataPipeline / ComparePipeline 输出到 ReportPipeline，
实现"数据分析 → 报告生成"的一站式自动化。
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from agent.config import get_settings

logger = logging.getLogger(__name__)


class ReportOrchestrator:
    """
    报告编排器：接收分析结果，自动构建章节、提取图表、生成文档。

    使用方式：
        orchestrator = ReportOrchestrator()
        report_path = orchestrator.orchestrate(
            analysis_result=analysis_dict,
            format="pdf",
            title="我的分析报告",
        )
    """

    def __init__(self):
        self.settings = get_settings()
        self.report_dir = Path(self.settings.report_output_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self._insight_pipeline = None

    def _get_insight_pipeline(self):
        """懒加载 InsightPipeline"""
        if self._insight_pipeline is None:
            from agent.core.pipelines.insight_pipeline import InsightPipeline
            self._insight_pipeline = InsightPipeline()
        return self._insight_pipeline

    def orchestrate(
        self,
        analysis_result: dict,
        format: str = "pdf",
        title: Optional[str] = None,
        use_ai_insights: bool = True,
    ) -> dict:
        """
        编排完整报告生成流程。

        Args:
            analysis_result: DataPipeline.analyze() 或 ComparePipeline.compare() 返回的字典
            format: 报告格式 ("pdf" / "docx")
            title: 报告标题（为空则自动生成）
            use_ai_insights: 是否使用 AI 洞察（为 True 时 LLM 解读数据写自然语言分析）

        Returns:
            {"status": "completed", "report_path": "...", "title": "...",
             "sections_count": N, "charts_embedded": N, "ai_insights": bool}
        """
        from agent.core.pipelines.report_pipeline import ReportPipeline

        # 1. 自动构建章节
        sections = self.build_sections_from_analysis(analysis_result)

        # 2. AI 洞察增强：用 LLM 解读数据，替换纯数值章节
        ai_insights_used = False
        if use_ai_insights and self._should_use_insights(analysis_result):
            try:
                sections = self._enrich_with_insights(sections, analysis_result)
                ai_insights_used = True
                logger.info("AI 洞察已融入报告章节")
            except Exception as e:
                logger.warning("AI 洞察生成失败，使用原始数值章节: %s", e)

        # 3. 自动生成标题
        auto_title = title or self._generate_title(analysis_result)

        # 4. 提取图表
        charts = self._extract_charts(analysis_result)

        # 5. 生成报告
        pipeline = ReportPipeline()
        if format == "docx":
            filepath = pipeline.generate_docx(auto_title, sections, charts)
        else:
            filepath = pipeline.generate_pdf(auto_title, sections, charts)

        logger.info(
            "报告已生成: %s (章节数=%d, 图表数=%d, AI洞察=%s)",
            filepath, len(sections), len(charts), ai_insights_used,
        )

        return {
            "status": "completed",
            "report_path": filepath,
            "title": auto_title,
            "sections_count": len(sections),
            "charts_embedded": len(charts),
            "ai_insights": ai_insights_used,
        }

    def build_sections_from_analysis(self, result: dict) -> list[dict]:
        """
        根据分析结果自动构建 Markdown 章节。

        自动检测分析类型：
        - 包含 "differences"/"highlights" → 对比分析
        - 包含 "statistics"/"columns" → 数据分析
        - 其他 → 通用结构
        """
        if "differences" in result or "highlights" in result:
            return self._build_compare_sections(result)
        elif "statistics" in result or "columns" in result:
            return self._build_data_analysis_sections(result)
        else:
            return self._build_generic_sections(result)

    # ==================== 章节构建 ====================

    def _build_data_analysis_sections(self, result: dict) -> list[dict]:
        """从数据分析结果构建章节"""
        sections = []

        # 概览
        shape = result.get("shape", {})
        columns = result.get("columns", [])
        overview_body = (
            f"数据文件: {result.get('file', '未知')}\n"
            f"数据规模: {shape.get('rows', '?')} 行 × {shape.get('columns', '?')} 列\n"
            f"字段列表: {', '.join(columns) if columns else '无'}"
        )
        sections.append({"heading": "数据概览", "body": overview_body})

        # 描述统计
        stats = result.get("statistics", {})
        if stats:
            stats_body_lines = []
            for col, info in stats.items():
                stats_body_lines.append(
                    f"**{col}**: 均值={info.get('mean', 'N/A')}, "
                    f"中位数={info.get('median', 'N/A')}, "
                    f"标准差={info.get('std', 'N/A')}, "
                    f"最小值={info.get('min', 'N/A')}, "
                    f"最大值={info.get('max', 'N/A')}, "
                    f"缺失值={info.get('missing', 0)}"
                )
            sections.append({"heading": "描述统计", "body": "\n".join(stats_body_lines)})

        # 异常值
        outliers = result.get("outliers", {})
        if outliers:
            out_body_lines = []
            for col, info in outliers.items():
                out_body_lines.append(
                    f"**{col}**: 异常值 {info.get('count', 0)} 个 "
                    f"({info.get('percentage', 0)}%), "
                    f"正常范围 {info.get('range', 'N/A')}"
                )
            sections.append({"heading": "异常值检测", "body": "\n".join(out_body_lines)})

        # 相关性
        corrs = result.get("correlations", [])
        if corrs:
            corr_body_lines = []
            for pair in corrs:
                val = pair.get("correlation", 0)
                strength = "强" if abs(val) > 0.7 else "中等" if abs(val) > 0.4 else "弱"
                corr_body_lines.append(
                    f"**{pair.get('col_a', '?')}** ↔ **{pair.get('col_b', '?')}**: "
                    f"{val} ({strength}相关)"
                )
            sections.append({"heading": "相关性分析", "body": "\n".join(corr_body_lines)})

        return sections

    def _build_compare_sections(self, result: dict) -> list[dict]:
        """从对比分析结果构建章节"""
        sections = []

        overview_body = (
            f"文件 A: {result.get('file_a', '未知')}\n"
            f"文件 B: {result.get('file_b', '未知')}\n"
            f"共同列: {', '.join(result.get('common_columns', [])) or '无'}"
        )
        sections.append({"heading": "对比概览", "body": overview_body})

        # 差异列
        diffs = result.get("differences", {})
        if diffs:
            diff_body_lines = []
            for col, info in diffs.items():
                diff_body_lines.append(
                    f"**{col}**: 变化 {info.get('change_pct', 'N/A')}% "
                    f"(从 {info.get('value_a', 'N/A')} → {info.get('value_b', 'N/A')})"
                )
            sections.append({"heading": "关键差异", "body": "\n".join(diff_body_lines)})

        # 高亮
        highlights = result.get("highlights", [])
        if highlights:
            hl_body = "\n".join(
                f"- **{h.get('column', '?')}**: {h.get('change_pct', '?')}% ({h.get('detail', '')})"
                for h in highlights
            )
            sections.append({"heading": "显著变化 (>10%)", "body": hl_body})

        return sections

    def _build_generic_sections(self, result: dict) -> list[dict]:
        """通用结构回退"""
        return result.get("sections", [{
            "heading": "分析结果",
            "body": json.dumps(result, ensure_ascii=False, indent=2),
        }])

    # ==================== AI 洞察集成 ====================

    def _should_use_insights(self, result: dict) -> bool:
        """判断是否应该启用 AI 洞察（有足够统计数据时）"""
        stats = result.get("statistics", {})
        return len(stats) >= 1

    def _enrich_with_insights(self, sections: list[dict], result: dict) -> list[dict]:
        """
        用 LLM 洞察替换报告章节的数值罗列。

        洞察映射：
        - overview     → 数据概览章节
        - statistics   → 描述统计章节
        - outliers     → 异常值检测章节
        - correlation  → 相关性分析章节
        - suggestion   → 追加"综合建议"章节
        """
        pipeline = self._get_insight_pipeline()
        insights = pipeline.generate(result)

        # 洞察 → 章节映射
        insight_map = {
            "数据概览": insights.get("overview", ""),
            "描述统计": insights.get("statistics", ""),
            "异常值检测": insights.get("outliers", ""),
            "相关性分析": insights.get("correlation", ""),
        }

        enriched = []
        for section in sections:
            heading = section.get("heading", "")
            insight_text = insight_map.get(heading, "")
            if insight_text:
                # 用 AI 洞察替换原始数值 body
                section["body"] = insight_text
            enriched.append(section)

        # 追加综合建议章节
        suggestion = insights.get("suggestion", "")
        if suggestion:
            enriched.append({"heading": "综合建议", "body": suggestion})

        return enriched

    # ==================== 辅助方法 ====================

    def _generate_title(self, result: dict) -> str:
        """根据分析结果自动生成标题"""
        if "differences" in result:
            name_a = Path(result.get("file_a", "A")).stem
            name_b = Path(result.get("file_b", "B")).stem
            return f"数据对比报告 - {name_a} vs {name_b}"
        elif "statistics" in result or "columns" in result:
            name = Path(result.get("file", "data")).stem
            return f"数据分析报告 - {name}"
        return f"分析报告 - {datetime.now().strftime('%Y%m%d')}"

    def _extract_charts(self, result: dict) -> list[str]:
        """提取分析结果中引用的图表路径"""
        charts = result.get("charts", [])
        if not charts:
            # 尝试从 compare 结果提取
            charts = result.get("charts", [])

        # 验证文件存在
        valid_charts = []
        for c in charts:
            p = Path(c)
            if p.exists():
                valid_charts.append(str(p))
            elif not Path(c).is_absolute():
                # 尝试相对路径
                workspace = Path(self.settings.tool_file_workspace)
                abs_path = workspace / c
                if abs_path.exists():
                    valid_charts.append(str(abs_path))
        return valid_charts


# 便捷函数
def orchestrate_report(
    analysis_result: dict,
    format: str = "pdf",
    title: Optional[str] = None,
    use_ai_insights: bool = True,
) -> dict:
    """快捷编排分析结果 → 报告"""
    return ReportOrchestrator().orchestrate(analysis_result, format, title, use_ai_insights)
