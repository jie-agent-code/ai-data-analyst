"""
测试数据分析工具
"""
import json
import tempfile
from pathlib import Path

import pytest

from agent.tools.data_tools import analyze_tabular_data


class TestAnalyzeTabularData:
    """测试 analyze_tabular_data 工具"""

    def test_missing_file(self):
        """文件不存在应返回错误"""
        result = analyze_tabular_data.invoke({"file_path": "nonexistent.csv"})
        data = json.loads(result)
        assert "error" in data

    def test_csv_analysis(self, monkeypatch):
        """CSV 文件应能正常分析"""
        import pandas as pd

        # 创建临时 CSV
        tmp_file = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        df = pd.DataFrame({
            "name": ["A", "B", "C", "D", "E"],
            "value": [10, 20, 30, 40, 50],
            "score": [88.5, 92.0, 76.3, 85.1, 91.7],
        })
        df.to_csv(tmp_file.name, index=False)
        tmp_file.close()

        try:
            result = analyze_tabular_data.invoke({"file_path": tmp_file.name})
            data = json.loads(result)
            assert data.get("status") == "completed"
            shape = data.get("shape", {})
            assert shape.get("rows") == 5
            assert shape.get("columns") == 3
        finally:
            Path(tmp_file.name).unlink(missing_ok=True)

    def test_xlsx_analysis(self, monkeypatch):
        """Excel 文件应能正常分析"""
        import pandas as pd

        tmp_file = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
        df = pd.DataFrame({"col_a": [1, 2, 3], "col_b": [4.0, 5.0, 6.0]})
        df.to_excel(tmp_file.name, index=False, engine="openpyxl")
        tmp_file.close()

        try:
            result = analyze_tabular_data.invoke({"file_path": tmp_file.name})
            data = json.loads(result)
            assert data.get("status") == "completed"
            assert data.get("shape", {}).get("columns") == 2
        finally:
            Path(tmp_file.name).unlink(missing_ok=True)

    def test_outliers_detection(self, monkeypatch):
        """异常值检测应正常识别离群点"""
        import pandas as pd

        tmp_file = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        df = pd.DataFrame({
            "normal": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            "with_outlier": [10, 11, 12, 13, 14, 15, 16, 17, 18, 100],
        })
        df.to_csv(tmp_file.name, index=False)
        tmp_file.close()

        try:
            result = analyze_tabular_data.invoke({"file_path": tmp_file.name, "analysis_type": "outliers"})
            data = json.loads(result)
            # 应该检测到 with_outlier 列有异常值
            outliers = data.get("outliers", {})
            assert "with_outlier" in outliers
        finally:
            Path(tmp_file.name).unlink(missing_ok=True)
