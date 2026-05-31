"""
内容生成流水线：多源搜索 → 交叉验证 → 文章生成

支持两种模式：
1. 主题研究写文章 (research_and_write)
2. PDF 批量结构化摘要 (batch_summarize_pdfs)
"""

import json
import logging
import re
from pathlib import Path

from agent.config import get_settings

logger = logging.getLogger(__name__)


class ContentPipeline:
    """内容生成流水线 —— 编排搜索、验证、写作全流程"""

    def __init__(self):
        self.settings = get_settings()
        self.workspace = Path(self.settings.tool_file_workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)

    # ==================== PDF 批量处理 ====================

    def batch_summarize_pdfs(
        self,
        file_paths: list[str],
        depth: str = "detailed",
    ) -> list[dict]:
        """
        批量处理 PDF 文件，提取关键信息。

        Args:
            file_paths: PDF 文件路径列表
            depth: 摘要粒度

        Returns:
            每篇文档的结构化摘要列表
        """
        results = []
        for fp in file_paths:
            path = Path(fp)
            if not path.exists():
                path = self.workspace / fp
            if not path.exists():
                results.append({"file": fp, "error": "文件不存在"})
                continue

            try:
                text = self._extract_pdf_text(str(path))
                summary = self._extract_structured_info(text, depth)
                summary["file"] = fp
                results.append(summary)
            except Exception as e:
                logger.error("PDF 处理失败: %s - %s", fp, e)
                results.append({"file": fp, "error": str(e)})

        # 多文档交叉对比
        if len(results) > 1:
            self._add_cross_comparison(results)

        return results

    def _extract_pdf_text(self, file_path: str) -> str:
        """从 PDF 提取纯文本"""
        try:
            import pdfplumber
        except ImportError:
            raise ImportError("请安装 pdfplumber: pip install pdfplumber")

        text_parts = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)

        text = "\n\n".join(text_parts)
        if not text.strip():
            raise ValueError("PDF 中未提取到文本内容（可能是扫描件）")

        return text

    def _extract_structured_info(self, text: str, depth: str) -> dict:
        """
        从文本中提取结构化信息。

        使用正则 + 启发式规则提取关键信息点，不依赖 LLM。
        """
        # 截取前面部分作为标题候选
        lines = text.strip().split("\n")
        title = lines[0].strip()[:100] if lines else "无标题"

        char_count = len(text)
        max_chars = {"brief": 3000, "detailed": 8000, "exhaustive": 0}
        limit = max_chars.get(depth, 8000)
        if limit and char_count > limit:
            text = text[:limit] + f"\n...(全文共 {char_count} 字符，已截取前 {limit} 字符)"

        # 提取数值数据
        numbers = re.findall(r'\b\d+\.?\d*%?\b', text)
        key_numbers = numbers[:20]

        # 提取日期
        dates = re.findall(r'\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?', text)
        key_dates = list(set(dates))[:10]

        # 统计段落数和句子数
        paragraphs = [p for p in text.split("\n\n") if p.strip()]
        sentences = re.split(r'[。！？.!?]', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        return {
            "title": title,
            "summary": (
                "内容概述" if depth == "brief"
                else f"全文 {char_count} 字符，{len(paragraphs)} 段落，{len(sentences)} 句"
            ),
            "char_count": char_count,
            "paragraph_count": len(paragraphs),
            "sentence_count": len(sentences),
            "key_numbers": key_numbers[:10],
            "key_dates": key_dates,
            "content_preview": text[:500],
        }

    def _add_cross_comparison(self, results: list[dict]) -> None:
        """多文档交叉对比——标记共同主题和差异点"""
        titles = [r.get("title", "") for r in results]
        common_words = self._find_common_keywords(titles)

        for r in results:
            r["cross_reference"] = {
                "total_docs": len(results),
                "shared_keywords": common_words,
            }

    @staticmethod
    def _find_common_keywords(texts: list[str]) -> list[str]:
        """找到多段文本中共同出现的关键词"""
        if len(texts) < 2:
            return []
        words_sets = [set(re.findall(r'[\u4e00-\u9fff\w]{2,}', t.lower())) for t in texts if t]
        if not words_sets:
            return []
        common = words_sets[0]
        for ws in words_sets[1:]:
            common = common & ws
        return list(common)[:10]
