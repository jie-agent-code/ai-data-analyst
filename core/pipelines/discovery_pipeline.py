"""
主动发现引擎

分析数据后自动扫描异常模式、生成追问方向，实现"分析→发现→引导追问"的交互闭环。

分两步：
1. 规则引擎（纯 Python）：跨维度对比、趋势突变、指标矛盾检测
2. LLM 润色：将规则发现转为自然语言发现卡片 + 追问建议
"""

import json
import logging
from typing import Any, Optional

from agent.config import get_settings

logger = logging.getLogger(__name__)

# Discovery LLM prompt：将规则发现转为自然语言
_DISCOVERY_SYSTEM_PROMPT = """你是一位数据分析师。我将提供一些数据中发现的异常模式，请将它们转化为简明的"发现卡片"。

每条发现卡片格式：
- 用一句话描述异常（20字以内）
- 用一条数据事实支撑（15字以内）
- 给出一个自然的追问问题（为用户提供深入方向）

输出格式（严格 JSON 数组，不要额外文字）：
[
  {"title": "发现标题", "sev": "high|med|low", "fact": "数据事实", "question": "追问问题", "strategy": "深入分析策略"},
  ...
]

severity 判断：跨维度差异>2倍 → high，趋势突变>10% → med，矛盾模式 → low"""


class DiscoveryPipeline:
    """
    主动发现引擎。

    使用方式：
        pipeline = DiscoveryPipeline()
        cards = pipeline.discover(analysis_result, df)

    Returns:
        list[dict] 发现卡片列表
    """

    def __init__(self):
        self.settings = get_settings()
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from agent.core.model_factory import ModelFactory
                orig_temp = self.settings.agent_temperature
                self.settings.agent_temperature = 0.3
                self._model = ModelFactory(self.settings).create()
                self.settings.agent_temperature = orig_temp
            except Exception:
                self._model = None
        return self._model

    def discover(self, analysis_result: dict, df: Any = None) -> list[dict]:
        """
        主入口：规则引擎扫描 + LLM 润色。

        Args:
            analysis_result: DataPipeline.analyze() 结果
            df: pandas DataFrame（可选，用于更精确的维度分析）

        Returns:
            发现卡片列表，每张卡包含 title/sev/fact/question/strategy
        """
        # 阶段1：规则引擎
        raw_findings = self._scan_rules(analysis_result, df)
        if not raw_findings:
            return []

        # 阶段2：LLM 润色
        try:
            return self._polish_with_llm(raw_findings)
        except Exception as e:
            logger.warning("LLM 润色失败，使用规则模板: %s", e)
            return self._template_polish(raw_findings)

    # ==================== 规则引擎 ====================

    def _scan_rules(self, result: dict, df=None) -> list[dict]:
        """扫描所有规则，收集原始发现"""
        findings: list[dict] = []

        # 规则1：跨维度异常
        findings.extend(self._rule_cross_dimension(result))

        # 规则2：趋势突变
        findings.extend(self._rule_trend_spike(result))

        # 规则3：指标矛盾
        findings.extend(self._rule_metric_contradiction(result))

        # 规则4：异常值集中
        findings.extend(self._rule_outlier_concentration(result))

        # 去重 + 按严重度排序
        severity_order = {"high": 0, "med": 1, "low": 2}
        seen = set()
        unique = []
        for f in sorted(findings, key=lambda x: severity_order.get(x.get("sev", "low"), 2)):
            key = (f.get("title", ""), f.get("fact", ""))
            if key not in seen:
                seen.add(key)
                unique.append(f)

        # 最多5条
        return unique[:5]

    def _rule_cross_dimension(self, result: dict) -> list[dict]:
        """规则1：跨维度对比异常"""
        findings = []
        dtypes = result.get("dtypes", {})
        columns = result.get("columns", [])
        stats = result.get("statistics", {})

        # 找分类列（object/int64 的低去重度列）
        cat_cols = []
        for col in columns:
            if col not in stats and col not in ("月份", "日期", "时间", "date", "month"):
                dtype = dtypes.get(col, "")
                if "object" in str(dtype) or "int" in str(dtype):
                    cat_cols.append(col)

        # 对每个数值列 -> 找分类列差异
        for cat_col in cat_cols[:2]:  # 最多检查2个分类维度
            # 尝试从分析结果中提取分组信息（如果有的话）
            # 简化为：按列名校验是否存在分组
            pass

        # 检测 stats 中 mean/median 差异大的列
        for col, info in stats.items():
            mean_v = info.get("mean", 0)
            median_v = info.get("median", 0)
            std_v = info.get("std", 0)
            if std_v > 0 and abs(mean_v - median_v) / std_v > 1.0:
                skew_dir = "右偏" if mean_v > median_v else "左偏"
                findings.append({
                    "title": f"{col} 分布严重{skew_dir}",
                    "sev": "med",
                    "fact": f"均值{mean_v} vs 中位数{median_v}，标准差{std_v}",
                    "question": f"{col} 是否存在异常极值拉高了均值？需要查看分布吗？",
                    "strategy": f"by_dimension:{col}",
                })

            # 检测范围跨度大的列
            min_v = info.get("min", 0)
            max_v = info.get("max", 0)
            if mean_v > 0 and (max_v - min_v) / abs(mean_v) > 3:
                findings.append({
                    "title": f"{col} 数值跨度异常大",
                    "sev": "med",
                    "fact": f"范围 [{min_v}, {max_v}]，跨度{(max_v-min_v)/mean_v:.0f}x均值",
                    "question": f"{col} 中哪些数据导致了这么大的差距？",
                    "strategy": f"by_outlier:{col}",
                })

        return findings

    def _rule_trend_spike(self, result: dict) -> list[dict]:
        """规则2：趋势突变检测"""
        findings = []
        stats = result.get("statistics", {})

        # 检测退货率、满意度等指标（列名含退/返/率/满意/评分）
        suspicious_cols = []
        for col in stats:
            if any(kw in str(col).lower() for kw in ("退", "返", "率", "满意", "评分", "流失")):
                suspicious_cols.append(col)

        for col in suspicious_cols:
            info = stats[col]
            std_v = info.get("std", 0)
            mean_v = info.get("mean", 0)
            if mean_v > 0 and std_v / mean_v > 0.3:
                findings.append({
                    "title": f"{col} 波动显著，可能存在突变",
                    "sev": "med",
                    "fact": f"标准差{std_v}，变异系数{std_v/mean_v:.1%}",
                    "question": f"{col} 在哪个月份/产品上出现了突变？需要按月拆解吗？",
                    "strategy": f"by_trend:{col}",
                })

        # 检测连续月份的增长/下降趋势
        # （简化：检查 correlations 中是否有月份相关）
        corrs = result.get("correlations", [])
        for pair in corrs:
            if pair.get("correlation", 0) > 0.75:
                findings.append({
                    "title": f"{pair['col_a']} 与 {pair['col_b']} 强正相关",
                    "sev": "med",
                    "fact": f"相关系数 {pair['correlation']}",
                    "question": f"这两个指标之间的因果关系是什么？需要交叉分析吗？",
                    "strategy": f"by_correlation:{pair.get('col_a','')}+{pair.get('col_b','')}",
                })

        return findings

    def _rule_metric_contradiction(self, result: dict) -> list[dict]:
        """规则3：指标矛盾模式"""
        findings = []
        stats = result.get("statistics", {})

        # 找"高X + 高Y"的矛盾组合
        # 例如：高退货率 + 高满意度，高销量 + 低利润
        metrics = {}
        for col, info in stats.items():
            name = str(col).lower()
            mean_v = info.get("mean", 0)
            if any(kw in name for kw in ("退", "退货", "返")):
                metrics["return"] = (col, mean_v)
            elif any(kw in name for kw in ("满意", "评分", "好评")):
                metrics["satisfaction"] = (col, mean_v)
            elif any(kw in name for kw in ("利", "profit", "毛利")):
                metrics["profit"] = (col, mean_v)
            elif any(kw in name for kw in ("销", "sale", "售")):
                metrics["sales"] = (col, mean_v)

        # 检查矛盾：高退货率 + 高满意度
        if "return" in metrics and "satisfaction" in metrics:
            ret_col, ret_val = metrics["return"]
            sat_col, sat_val = metrics["satisfaction"]
            # 简化判断：退货率 > 2% 且 满意度 > 85
            if ret_val > 2 and sat_val > 85:
                findings.append({
                    "title": "高退货率伴随高满意度，值得警惕",
                    "sev": "high",
                    "fact": f"{ret_col}={ret_val}% 但 {sat_col}={sat_val}",
                    "question": "高满意度下为何仍有高退货？是否某个产品/地区拖了后腿？",
                    "strategy": "by_dimension:产品,地区",
                })

        return findings

    def _rule_outlier_concentration(self, result: dict) -> list[dict]:
        """规则4：异常值集中检测"""
        findings = []
        outliers = result.get("outliers", {})

        for col, info in outliers.items():
            pct = info.get("percentage", 0)
            count = info.get("count", 0)
            if pct > 5:
                findings.append({
                    "title": f"{col} 异常值比例偏高 ({pct}%)",
                    "sev": "high" if pct > 10 else "med",
                    "fact": f"{count} 个异常值，占比 {pct}%",
                    "question": f"{col} 的异常值集中在哪些维度？是否需要清洗或单独分析？",
                    "strategy": f"by_outlier:{col}",
                })

        return findings

    # ==================== LLM 润色 ====================

    def _polish_with_llm(self, raw_findings: list[dict]) -> list[dict]:
        """LLM 将规则发现转为自然语言卡片"""
        model = self._get_model()
        if model is None:
            return self._template_polish(raw_findings)

        # 构造 prompt
        facts_text = json.dumps(raw_findings, ensure_ascii=False, indent=2)
        user_msg = f"请将以下发现转为自然语言卡片：\n\n{facts_text}"

        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            messages = [
                SystemMessage(content=_DISCOVERY_SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ]
            response = model.invoke(messages)
            text = str(response.content) if hasattr(response, "content") else str(response)

            # 提取 JSON
            cards = self._extract_json(text)
            if cards:
                return cards
        except Exception as e:
            logger.warning("LLM 润色调用失败: %s", e)

        return self._template_polish(raw_findings)

    def _extract_json(self, text: str) -> Optional[list]:
        """从 LLM 输出中提取 JSON 数组"""
        # 尝试直接解析
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass

        # 提取 ```json ... ``` 块
        import re
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # 提取第一个 [ ... ] 数组
        match = re.search(r"\[[\s\S]*\]", text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return None

    # ==================== 模板回退 ====================

    def _template_polish(self, raw_findings: list[dict]) -> list[dict]:
        """规则模板：不依赖 LLM，直接生成格式化卡片"""
        cards = []
        for f in raw_findings:
            title = f.get("title", "发现异常")
            sev = f.get("sev", "low")
            fact = f.get("fact", "")
            question = f.get("question", "需要深入分析吗？")
            strategy = f.get("strategy", "")

            cards.append({
                "title": title,
                "sev": sev,
                "fact": fact,
                "question": question,
                "strategy": strategy,
            })

        return cards
