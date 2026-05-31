"""
报告生成流水线：将分析结果编排为 PDF / Word 专业文档
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from agent.config import get_settings

logger = logging.getLogger(__name__)


class ReportPipeline:
    """报告生成流水线 —— 编排专业 PDF / Word 文档"""

    def __init__(self):
        self.settings = get_settings()
        self.report_dir = Path(self.settings.report_output_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def generate_pdf(
        self,
        title: str,
        sections: list[dict],
        charts: Optional[list[str]] = None,
    ) -> str:
        """
        生成 PDF 报告。

        Args:
            title: 报告标题
            sections: 章节内容列表 [{"heading": "...", "body": "..."}, ...]
            charts: 要嵌入的图表文件路径列表

        Returns:
            生成的 PDF 文件路径
        """
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import cm
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Image,
                PageBreak, Table, TableStyle,
            )
            from reportlab.lib import colors
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
        except ImportError:
            raise ImportError("请安装 reportlab: pip install reportlab")

        filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        filepath = self.report_dir / filename

        doc = SimpleDocTemplate(
            str(filepath),
            pagesize=A4,
            rightMargin=2 * cm,
            leftMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )

        styles = getSampleStyleSheet()
        title_style = styles["Title"]
        heading_style = styles["Heading1"]
        body_style = styles["BodyText"]

        story = []

        # 封面标题
        story.append(Spacer(1, 2 * cm))
        story.append(Paragraph(title, title_style))
        story.append(Spacer(1, 0.5 * cm))
        story.append(Paragraph(
            f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            ParagraphStyle("meta", parent=body_style, fontSize=10, textColor=colors.grey),
        ))
        story.append(Spacer(1, 1 * cm))

        # 各章节
        for i, sec in enumerate(sections, 1):
            heading = sec.get("heading", f"第 {i} 章")
            body = sec.get("body", "")

            story.append(Paragraph(heading, heading_style))
            story.append(Spacer(1, 0.3 * cm))

            for paragraph in body.split("\n"):
                paragraph = paragraph.strip()
                if paragraph:
                    story.append(Paragraph(paragraph, body_style))
                    story.append(Spacer(1, 0.15 * cm))

            story.append(Spacer(1, 0.5 * cm))

        # 嵌入图表
        if charts:
            story.append(Paragraph("附录：分析图表", heading_style))
            for chart_path in charts:
                p = Path(chart_path)
                if p.exists():
                    try:
                        img = Image(str(p), width=14 * cm, height=8 * cm)
                        story.append(img)
                        story.append(Spacer(1, 0.3 * cm))
                    except Exception as e:
                        logger.warning("图表嵌入失败 %s: %s", p, e)

        doc.build(story)
        logger.info("PDF 报告已生成: %s", filepath)
        return str(filepath)

    def generate_docx(
        self,
        title: str,
        sections: list[dict],
        charts: Optional[list[str]] = None,
    ) -> str:
        """
        生成 Word 报告。

        Args:
            title: 报告标题
            sections: 章节内容列表
            charts: 要嵌入的图表文件路径列表

        Returns:
            生成的 .docx 文件路径
        """
        try:
            from docx import Document
            from docx.shared import Inches, Pt, RGBColor
            from docx.enum.text import WD_ALIGN_PARAGRAPH
        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")

        filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
        filepath = self.report_dir / filename

        doc = Document()

        # 设置默认字体
        style = doc.styles["Normal"]
        font = style.font
        font.name = "Segoe UI"
        font.size = Pt(11)

        # 封面标题
        title_para = doc.add_heading(title, level=0)
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

        meta = doc.add_paragraph()
        meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
        meta_run = meta.add_run(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        meta_run.font.size = Pt(10)
        meta_run.font.color.rgb = RGBColor(128, 128, 128)

        doc.add_paragraph()  # 空行

        # 各章节
        for i, sec in enumerate(sections, 1):
            heading = sec.get("heading", f"第 {i} 章")
            body = sec.get("body", "")

            doc.add_heading(heading, level=1)

            for paragraph in body.split("\n"):
                paragraph = paragraph.strip()
                if paragraph:
                    p = doc.add_paragraph(paragraph)

            doc.add_paragraph()

        # 嵌入图表
        if charts:
            doc.add_heading("附录：分析图表", level=1)
            for chart_path in charts:
                p = Path(chart_path)
                if p.exists():
                    try:
                        doc.add_picture(str(p), width=Inches(5))
                        doc.add_paragraph(f"图表: {p.name}")
                    except Exception as e:
                        logger.warning("图表嵌入失败 %s: %s", p, e)

        doc.save(str(filepath))
        logger.info("Word 报告已生成: %s", filepath)
        return str(filepath)
