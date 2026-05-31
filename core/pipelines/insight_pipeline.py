"""
AI 洞察生成管道

接收 DataPipeline 输出的结构化统计数据，调用 LLM 生成自然语言分析洞察。
让报告不再是数字罗列，而是一份有观点、有结论的专业分析文档。
"""

import json
import logging
from typing import Any, Optional

from agent.config import get_settings
from agent.core.model_factory import ModelFactory

logger = logging.getLogger(__name__)

# 洞察 prompt 模板：引导 LLM 扮演数据分析师
_INSIGHT_SYSTEM_PROMPT = """你是一位资深数据分析师。请根据提供的统计数据，生成专业、简洁的中文分析洞察。

要求：
1. 使用中文输出
2. 不要重复原始数据，而是解读数据背后的含义
3. 关注异常、趋势、规律，给出可操作的业务建议
4. 每个部分控制在 3-5 句话以内
5. 使用 Markdown 格式，重要结论用 **加粗**
6. 语气专业但通俗易懂，面向非技术管理者

输出格式（严格按此结构）：
## 数据概览解读
[对数据规模、字段构成、数据质量的整体判断]

## 关键统计洞察
[对各列的均值、分布、极值的业务解读，指出值得关注的指标]

## 异常值分析
[异常值的业务风险评估和可能原因分析]

## 相关性发现
[相关列之间可能存在的因果关系或业务联系]

## 综合建议
[基于以上分析的 2-3 条行动建议]

## 值得深入的方向
从以上分析中挑出 2-3 个最值得追问的方向，每个方向一句话（如"华东退货率异常，建议拆解到产品维度"），帮助用户决定下一步分析什么"""


class InsightPipeline:
    """
    AI 洞察生成管道。

    接收 DataPipeline.analyze() 的输出，调用 LLM 生成可嵌入报告的自然语言洞察。

    使用方式：
        pipeline = InsightPipeline()
        insights = pipeline.generate(result)
        # insights["overview"]  → 数据概览解读
        # insights["statistics"] → 关键统计洞察
        # insights["outliers"]   → 异常值分析
        # insights["correlation"]→ 相关性发现
        # insights["suggestion"] → 综合建议
    """

    def __init__(self, temperature: float = 0.3):
        self.settings = get_settings()
        self.temperature = temperature
        self._model = None
        self._cache: dict[int, dict] = {}  # 按数据哈希缓存

    def _get_model(self):
        """懒加载 LLM 实例"""
        if self._model is None:
            try:
                # 使用较低温度获得稳定输出
                orig_temp = self.settings.agent_temperature
                self.settings.agent_temperature = self.temperature
                self._model = ModelFactory(self.settings).create()
                self.settings.agent_temperature = orig_temp
            except Exception as e:
                logger.warning("InsightPipeline 模型初始化失败: %s，洞察将不可用", e)
                self._model = None
        return self._model

    def generate(self, analysis_result: dict) -> dict[str, str]:
        """
        生成分析洞察。

        Args:
            analysis_result: DataPipeline.analyze() 返回的字典

        Returns:
            {"overview": "...", "statistics": "...", "outliers": "...",
             "correlation": "...", "suggestion": "..."}
        """
        # 检查缓存
        result_hash = self._compute_hash(analysis_result)
        if result_hash in self._cache:
            logger.debug("命中洞察缓存")
            return self._cache[result_hash]

        try:
            insights = self._generate_insights(analysis_result)
            self._cache[result_hash] = insights
            return insights
        except Exception as e:
            logger.warning("洞察生成失败: %s，回退到数值模式", e)
            return self._fallback_insights(analysis_result)

    def _compute_hash(self, result: dict) -> int:
        """计算分析结果的简单哈希"""
        stats_str = json.dumps({
            "file": result.get("file", ""),
            "shape": result.get("shape", {}),
            "statistics": result.get("statistics", {}),
            "outliers": result.get("outliers", {}),
            "correlations": result.get("correlations", []),
        }, sort_keys=True, default=str)
        return hash(stats_str)

    def _generate_insights(self, result: dict) -> dict[str, str]:
        """调用 LLM 生成洞察"""
        model = self._get_model()
        if model is None:
            return self._fallback_insights(result)

        # 构造精简 prompt（大数据集只取关键信息）
        prompt_data = self._prepare_prompt_data(result)
        user_message = self._build_insight_prompt(prompt_data)

        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            messages = [
                SystemMessage(content=_INSIGHT_SYSTEM_PROMPT),
                HumanMessage(content=user_message),
            ]
            response = model.invoke(messages)
            raw_text = str(response.content) if hasattr(response, "content") else str(response)

            # 解析 LLM 输出到结构化字典
            return self._parse_insight_response(raw_text, result)

        except Exception as e:
            logger.warning("LLM 洞察生成调用失败: %s", e)
            return self._fallback_insights(result)

    def _prepare_prompt_data(self, result: dict) -> dict:
        """准备 prompt 数据：大数据集自动精简"""
        stats = result.get("statistics", {})
        outliers = result.get("outliers", {})
        correlations = result.get("correlations", [])
        shape = result.get("shape", {})

        # 采样：取 top 5 高方差列
        sampled_stats: dict[str, Any] = {}
        if len(stats) > 5:
            variance_cols = sorted(
                stats.items(),
                key=lambda x: abs(x[1].get("std", 0)),
                reverse=True,
            )[:5]
            sampled_stats = dict(variance_cols)
            sampled_stats["_note"] = f"（共 {len(stats)} 列，仅展示方差最大的 5 列）"
        else:
            sampled_stats = dict(stats)

        return {
            "file": result.get("file", "未知"),
            "shape": {"rows": shape.get("rows", "?"), "columns": shape.get("columns", "?")},
            "columns": result.get("columns", [])[:10],
            "statistics": sampled_stats,
            "outliers": dict(list(outliers.items())[:5]),
            "correlations": correlations[:3],
        }

    def _build_insight_prompt(self, data: dict) -> str:
        """构造 LLM 输入 prompt"""
        lines = ["请分析以下数据的统计特征，生成洞察：\n"]
        lines.append(f"- 文件名: {data.get('file', '?')}")
        lines.append(f"- 数据规模: {json.dumps(data.get('shape', {}), ensure_ascii=False)}")
        lines.append(f"- 字段: {', '.join(data.get('columns', []))}")

        # 描述统计
        stats = data.get("statistics", {})
        if stats:
            lines.append("\n## 描述统计\n")
            for col, info in stats.items():
                if col.startswith("_"):
                    lines.append(info)
                    continue
                lines.append(
                    f"- **{col}**: 均值={info.get('mean', '?')}, "
                    f"中位数={info.get('median', '?')}, "
                    f"标准差={info.get('std', '?')}, "
                    f"范围 [{info.get('min', '?')}, {info.get('max', '?')}], "
                    f"缺失 {info.get('missing', 0)} 条"
                )

        # 异常值
        outliers = data.get("outliers", {})
        if outliers:
            lines.append("\n## 异常值检测\n")
            for col, info in outliers.items():
                lines.append(
                    f"- **{col}**: {info.get('count', 0)} 个异常值 "
                    f"({info.get('percentage', 0)}%), "
                    f"正常范围 {info.get('range', '?')}"
                )

        # 相关性
        corrs = data.get("correlations", [])
        if corrs:
            lines.append("\n## 相关性（Top 3，按绝对值降序）\n")
            for pair in corrs:
                val = pair.get("correlation", 0)
                strength = "强" if abs(val) > 0.7 else "中等" if abs(val) > 0.4 else "弱"
                direction = "正" if val > 0 else "负"
                lines.append(
                    f"- **{pair.get('col_a', '?')}** ↔ **{pair.get('col_b', '?')}**: "
                    f"{val} ({strength}{direction}相关)"
                )

        return "\n".join(lines)

    def _parse_insight_response(self, raw_text: str, result: dict) -> dict[str, str]:
        """解析 LLM 输出为结构化洞察（按 ## 标题拆分章节）"""
        insights: dict[str, str] = {
            "overview": "",
            "statistics": "",
            "outliers": "",
            "correlation": "",
            "suggestion": "",
        }

        current_section = None
        section_lines: list[str] = []

        for line in raw_text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("## 数据概览") or stripped.startswith("## 概览"):
                if current_section and section_lines:
                    self._assign_section(current_section, "\n".join(section_lines), insights)
                current_section = "overview"
                section_lines = []
            elif stripped.startswith("## 关键统计") or stripped.startswith("## 统计"):
                if current_section and section_lines:
                    self._assign_section(current_section, "\n".join(section_lines), insights)
                current_section = "statistics"
                section_lines = []
            elif stripped.startswith("## 异常值"):
                if current_section and section_lines:
                    self._assign_section(current_section, "\n".join(section_lines), insights)
                current_section = "outliers"
                section_lines = []
            elif stripped.startswith("## 相关性"):
                if current_section and section_lines:
                    self._assign_section(current_section, "\n".join(section_lines), insights)
                current_section = "correlation"
                section_lines = []
            elif stripped.startswith("## 综合建议") or stripped.startswith("## 建议"):
                if current_section and section_lines:
                    self._assign_section(current_section, "\n".join(section_lines), insights)
                current_section = "suggestion"
                section_lines = []
            elif stripped.startswith("## "):
                # 其他未知标题，忽略
                pass
            else:
                section_lines.append(line)

        # 处理最后一段
        if current_section and section_lines:
            self._assign_section(current_section, "\n".join(section_lines), insights)

        # 如果解析为空（LLM 没按格式输出），全文作为 statistics
        if not any(insights.values()):
            insights["statistics"] = raw_text.strip()

        return insights

    def _assign_section(self, section: str, text: str, insights: dict[str, str]) -> None:
        """将文本分配到对应洞察字段"""
        text = text.strip()
        if not text:
            return
        if section in insights:
            insights[section] = text

    def _fallback_insights(self, result: dict) -> dict[str, str]:
        """LLM 不可用时的回退洞察（基于统计数据的规则式生成）"""
        stats = result.get("statistics", {})
        outliers = result.get("outliers", {})
        corrs = result.get("correlations", [])
        shape = result.get("shape", {})
        columns = result.get("columns", [])

        fallback: dict[str, str] = {}

        # 概览
        fallback["overview"] = (
            f"数据集包含 **{shape.get('rows', '?')} 行 × {shape.get('columns', '?')} 列**"
            f"，字段为 {', '.join(columns[:5])}" +
            (f"等（共 {len(columns)} 个字段）" if len(columns) > 5 else "")
        )

        # 统计
        stat_lines = []
        for col, info in stats.items():
            stat_lines.append(
                f"- **{col}**: 均值 {info.get('mean', '?')}, "
                f"中位数 {info.get('median', '?')}, "
                f"标准差 {info.get('std', '?')}, "
                f"范围 [{info.get('min', '?')}, {info.get('max', '?')}]"
            )
        fallback["statistics"] = "\n".join(stat_lines) if stat_lines else "无可用统计信息"

        # 异常值
        if outliers:
            out_lines = []
            for col, info in outliers.items():
                out_lines.append(
                    f"- **{col}**: 发现 {info.get('count', 0)} 个异常值 "
                    f"({info.get('percentage', 0)}%)"
                )
            fallback["outliers"] = "\n".join(out_lines)
        else:
            fallback["outliers"] = "未检测到显著异常值"

        # 相关性
        if corrs:
            corr_lines = []
            for pair in corrs:
                val = pair.get("correlation", 0)
                strength = "强" if abs(val) > 0.7 else "中等" if abs(val) > 0.4 else "弱"
                direction = "正" if val > 0 else "负"
                corr_lines.append(
                    f"- **{pair.get('col_a', '?')}** ↔ **{pair.get('col_b', '?')}**: "
                    f"{val}（{strength}{direction}相关）"
                )
            fallback["correlation"] = "\n".join(corr_lines)
        else:
            fallback["correlation"] = "数值列不足，无法计算相关性"

        # 建议
        fallback["suggestion"] = "（AI 洞察不可用，请查看原始数据进行分析）"

        return fallback

    def generate_discoveries(self, analysis_result: dict) -> list[dict]:
        """
        调用 DiscoveryPipeline 生成发现卡片。

        这是对外部发现引擎的桥接，优先使用 InsightPipeline 内部的模型实例。

        Returns:
            发现卡片列表
        """
        try:
            from agent.core.pipelines.discovery_pipeline import DiscoveryPipeline
            dp = DiscoveryPipeline()
            return dp.discover(analysis_result)
        except Exception as e:
            logger.warning("DiscoveryPipeline 调用失败: %s", e)
            return []

    def clear_cache(self) -> None:
        """清除洞察缓存"""
        self._cache.clear()
