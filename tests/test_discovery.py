"""
测试 DiscoveryPipeline — 核心差异点：主动发现引擎的规则扫描能力
不依赖 LLM API，只测规则引擎和模板回退。
"""
import pytest
from agent.core.pipelines.discovery_pipeline import DiscoveryPipeline


class TestDiscoveryRules:
    """测试 4 条规则引擎的独立扫描能力"""

    @pytest.fixture
    def pipeline(self):
        return DiscoveryPipeline()

    @pytest.fixture
    def sales_mock(self):
        """模拟 DataPipeline 输出的销售分析结果"""
        return {
            "file": "sales_data.csv",
            "shape": {"rows": 36, "columns": 7},
            "columns": ["月份", "产品", "地区", "销售额", "销量", "利润", "退货率", "客户满意度"],
            "statistics": {
                "销售额": {"mean": 81500, "median": 72000, "std": 35000, "min": 35000, "max": 148000, "missing": 0},
                "利润": {"mean": 22000, "median": 19500, "std": 12000, "min": 9800, "max": 47000, "missing": 0},
                "退货率": {"mean": 2.1, "median": 1.85, "std": 1.1, "min": 0.6, "max": 4.2, "missing": 0},
                "客户满意度": {"mean": 89.5, "median": 90, "std": 4.5, "min": 82, "max": 97, "missing": 0},
            },
            "outliers": {
                "退货率": {"count": 2, "percentage": 5.6, "range": "[0.1, 3.9]"},
            },
            "correlations": [
                {"col_a": "销售额", "col_b": "利润", "correlation": 0.96},
                {"col_a": "退货率", "col_b": "客户满意度", "correlation": -0.65},
            ],
        }

    def test_rule_metric_contradiction(self, pipeline, sales_mock):
        """规则：高退货率+高满意度矛盾检测"""
        findings = pipeline._rule_metric_contradiction(sales_mock)
        assert len(findings) >= 1, "应检测到高退货率与高满意度的矛盾"
        contradiction = findings[0]
        assert contradiction["sev"] == "high"
        assert "退货" in contradiction["title"]

    def test_rule_outlier_concentration(self, pipeline, sales_mock):
        """规则：异常值集中检测"""
        findings = pipeline._rule_outlier_concentration(sales_mock)
        assert len(findings) >= 1, "退货率异常值超过5%应被检测"
        outlier = findings[0]
        assert "退货率" in outlier["title"]
        assert "5.6" in outlier["fact"]

    def test_scan_and_polish(self, pipeline, sales_mock):
        """集成：规则扫描 + 模板回退（无 LLM）"""
        # 规则扫描
        raw = pipeline._scan_rules(sales_mock, None)
        assert len(raw) >= 3, f"应至少发现3条异常，实际{len(raw)}条"

        # 模板润色
        cards = pipeline._template_polish(raw)
        assert len(cards) == len(raw), "模板润色应保留所有发现"

        # 卡片结构校验
        for card in cards:
            assert "title" in card
            assert "sev" in card, f"卡片缺少 sev: {card}"
            assert "fact" in card
            assert "question" in card
            assert "strategy" in card
            assert card["sev"] in ("high", "med", "low"), f"无效 severity: {card['sev']}"

        # 卡片应按严重度排序（high → med → low）
        sev_order = {"high": 0, "med": 1, "low": 2}
        for i in range(len(cards) - 1):
            assert sev_order[cards[i]["sev"]] <= sev_order[cards[i + 1]["sev"]], \
                "卡片未按严重度排序"
