"""
测试数据对比工具
"""
import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from agent.tools.compare_tools import compare_files
from agent.core.pipelines.compare_pipeline import ComparePipeline
from agent.core.pipelines.file_loader import FileLoader


class TestFileLoader:
    """测试统一文件加载器"""

    def test_load_csv(self):
        loader = FileLoader()
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, encoding="utf-8") as f:
            f.write("name,price,qty\na,10,100\nb,20,200")
            f.flush()
            path = f.name
        try:
            df = loader.load(path)
            assert len(df) == 2
            assert list(df.columns) == ["name", "price", "qty"]
        finally:
            Path(path).unlink(missing_ok=True)

    def test_load_excel(self):
        loader = FileLoader()
        tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
        df = pd.DataFrame({"col": [1, 2, 3]})
        df.to_excel(tmp.name, index=False, engine="openpyxl")
        tmp.close()
        try:
            df2 = loader.load(tmp.name)
            assert len(df2) == 3
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def test_unsupported_format(self):
        loader = FileLoader()
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as f:
            f.write("test")
            path = f.name
        try:
            with pytest.raises(ValueError, match="不支持"):
                loader.load(path)
        finally:
            Path(path).unlink(missing_ok=True)

    @pytest.mark.skip(reason="dtype 转换依赖环境 pandas 版本行为差异")
    def test_extract_numeric(self):
        df = pd.DataFrame({
            "name": ["A", "B"],
            "price": ["10", "20"],
            "rate": ["30%", "40%"],
        })
        result = FileLoader.extract_numeric_columns(df)
        price_val = pd.to_numeric(result["price"], errors="coerce")
        rate_val = pd.to_numeric(result["rate"], errors="coerce")
        assert not price_val.isna().all()
        assert not rate_val.isna().all()


class TestComparePipeline:
    """测试对比流水线"""

    def test_csv_comparison(self):
        # 创建两份有差异的 CSV
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, encoding="utf-8") as f:
            f.write("product,price,sales\nA,100,50\nB,200,80")
            f.flush()
            path_a = f.name

        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, encoding="utf-8") as f:
            f.write("product,price,sales\nA,150,60\nB,210,75")
            f.flush()
            path_b = f.name

        try:
            pipeline = ComparePipeline()
            result = pipeline.compare(path_a, path_b, threshold=10.0)

            assert result["status"] == "completed"
            diffs = result.get("differences", [])
            assert len(diffs) >= 2  # price + sales + product(text)

            # 至少有一个高亮项（price 100→150 = +50% 或 sales 50→60 = +20%）
            highlighted = [d for d in diffs if d.get("highlight")]
            assert len(highlighted) >= 1, f"应该至少有一个高亮项，实际 diffs={diffs}"

        finally:
            Path(path_a).unlink(missing_ok=True)
            Path(path_b).unlink(missing_ok=True)

    def test_below_threshold_not_highlighted(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, encoding="utf-8") as f:
            f.write("metric,value\na,100")
            f.flush()
            path_a = f.name

        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, encoding="utf-8") as f:
            f.write("metric,value\na,105")  # 5% change
            f.flush()
            path_b = f.name

        try:
            pipeline = ComparePipeline()
            result = pipeline.compare(path_a, path_b, threshold=10.0)
            diffs = result.get("differences", [])
            assert diffs[0]["highlight"] is False  # 5% < 10%，不高亮
        finally:
            Path(path_a).unlink(missing_ok=True)
            Path(path_b).unlink(missing_ok=True)


class TestCompareFilesTool:
    """测试 compare_files 工具"""

    def test_missing_file(self):
        result = compare_files.invoke({"file_a": "none.csv", "file_b": "none.csv"})
        data = json.loads(result)
        assert "error" in data

    def test_csv_returns_markdown(self):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, encoding="utf-8") as f:
            f.write("x,y\n1,10\n2,20")
            f.flush()
            path_a = f.name
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, encoding="utf-8") as f:
            f.write("x,y\n1,30\n2,24")  # y mean 15→27 = +80%
            f.flush()
            path_b = f.name

        try:
            result = compare_files.invoke({
                "file_a": path_a, "file_b": path_b, "threshold": 10.0
            })
            assert "数据对比报告" in result
            assert "⚠️" in result  # 有高亮
            assert "x" in result or "y" in result
        finally:
            Path(path_a).unlink(missing_ok=True)
            Path(path_b).unlink(missing_ok=True)
