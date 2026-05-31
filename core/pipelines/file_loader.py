"""
统一文件加载器

自动识别 CSV/Excel/PDF/Word 四种格式，提取结构化数据转为 pandas DataFrame。
"""

import logging
import re
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class FileLoader:
    """统一文件加载器 — 自动识别格式并转为 DataFrame"""

    # 支持的文件后缀
    _CSV_EXT  = {".csv", ".tsv"}
    _EXCEL_EXT = {".xlsx", ".xls"}
    _PDF_EXT   = {".pdf"}
    _DOCX_EXT  = {".docx"}

    def load(self, file_path: str) -> pd.DataFrame:
        """
        自动识别文件格式并加载为 DataFrame。

        Args:
            file_path: 文件路径

        Returns:
            提取到的 DataFrame（行=数据记录，列=字段）
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = path.suffix.lower()

        if ext in self._CSV_EXT:
            return self._load_csv(str(path))
        elif ext in self._EXCEL_EXT:
            return self._load_excel(str(path))
        elif ext in self._PDF_EXT:
            return self._load_pdf(str(path))
        elif ext in self._DOCX_EXT:
            return self._load_docx(str(path))
        else:
            raise ValueError(f"不支持的文件格式: {ext}（支持 .csv/.xlsx/.xls/.pdf/.docx）")

    def _load_csv(self, path: str) -> pd.DataFrame:
        """加载 CSV/TSV"""
        return pd.read_csv(path)

    def _load_excel(self, path: str) -> pd.DataFrame:
        """加载 Excel"""
        return pd.read_excel(path, engine="openpyxl")

    def _load_pdf(self, path: str) -> pd.DataFrame:
        """
        从 PDF 提取结构化数据。

        策略：
        1. 尝试提取表格 (pdfplumber extract_tables)
        2. 如果没表格，提取文本 → 尝试从文本中解析数值
        """
        try:
            import pdfplumber
        except ImportError:
            raise ImportError("请安装 pdfplumber: pip install pdfplumber")

        tables = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_tables = page.extract_tables()
                if page_tables:
                    for t in page_tables:
                        if t and len(t) > 1:
                            tables.append(t)

        if tables:
            # 取第一个非空表格
            first_table = tables[0]
            # 第一行作为列名
            columns = [str(c).strip() if c else f"col_{i}" for i, c in enumerate(first_table[0])]
            rows = first_table[1:]
            df = pd.DataFrame(rows, columns=columns)
            return df
        else:
            # 无表格 → 提取文本，尝试解析
            text = self._extract_pdf_text(path)
            return self._parse_text_to_df(text, path)

    def _extract_pdf_text(self, path: str) -> str:
        """提取 PDF 纯文本"""
        import pdfplumber
        parts = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    parts.append(t)
        return "\n".join(parts)

    def _load_docx(self, path: str) -> pd.DataFrame:
        """
        从 Word 文档提取表格数据。
        """
        try:
            from docx import Document
        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")

        doc = Document(path)

        if doc.tables:
            # 取最大的表格
            table = max(doc.tables, key=lambda t: len(t.rows))
            rows_data = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows_data.append(cells)

            if len(rows_data) > 1:
                columns = rows_data[0]
                df = pd.DataFrame(rows_data[1:], columns=columns)
                return df

        # 没表格 → 解析文本
        text = "\n".join(p.text for p in doc.paragraphs)
        return self._parse_text_to_df(text, path)

    def _parse_text_to_df(self, text: str, source: str = "") -> pd.DataFrame:
        """
        从纯文本中尝试解析结构化数据。
        识别行结构（如 "名称: 值" 或 "项目 数值" 模式）。
        """
        lines = [l.strip() for l in text.split("\n") if l.strip()]

        # 尝试找冒号分隔的键值对模式
        kv_pattern = re.compile(r'^(.+?)[:：]\s*(.+)$')
        kv_pairs = []
        for line in lines[:50]:
            m = kv_pattern.match(line)
            if m:
                kv_pairs.append((m.group(1).strip(), m.group(2).strip()))

        if len(kv_pairs) >= 2:
            keys = [k for k, v in kv_pairs]
            vals = [v for k, v in kv_pairs]
            return pd.DataFrame({"字段": keys, "值": vals})

        # 兜底：所有行作为文本列
        return pd.DataFrame({"内容": lines[:50]})

    @staticmethod
    def extract_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
        """提取数值列，尝试转换字符串数值"""
        result = df.copy()
        for col in result.columns:
            if result[col].dtype == object:
                try:
                    result[col] = pd.to_numeric(
                        result[col].astype(str).str.replace(r'[,%￥$¥]', '', regex=True),
                        errors='coerce'
                    )
                except Exception:
                    pass
        return result
