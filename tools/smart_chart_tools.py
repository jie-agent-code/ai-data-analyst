"""
智能图表工具

create_smart_chart: 接收 LLM 的图表决策，调用 SmartChartEngine 渲染。
支持自动标注（峰值/异常值/趋势线/均值线），比传统 chart_tools 更智能。
"""

import json
import logging
from pathlib import Path

from langchain_core.tools import tool

from agent.config import get_settings
from agent.core.pipelines.smart_chart import (
    ChartDecision,
    SmartChartEngine,
)

logger = logging.getLogger(__name__)


@tool
def create_smart_chart(
    data_json: str,
    chart_decision_json: str = "",
    column_name: str = "数据",
    filename: str = "smart_chart.png",
) -> str:
    """
    智能图表生成：自动分析数据特征并渲染带标注的专业图表。

    与传统 chart_tools 的区别：
    - 自动选择最优图表类型（直方图/箱线图/折线图/柱状图/饼图）
    - 自动标注关键数据点（峰值、谷值、均值线、中位线、趋势线）
    - 支持 LLM 通过 chart_decision_json 手动指定图表策略

    使用方式：
    1. 自动模式（推荐）：只传 data_json，引擎自动分析数据特征选择图表类型和标注策略
    2. 手动模式：同时传 chart_decision_json，LLM 自主决定图表类型和标注点

    Args:
        data_json: JSON 数组格式的数值，如 [10, 25, 15, 30, 20]，
                    或 带标签格式 {"标签1": 10, "标签2": 25, ...}
        chart_decision_json: [可选] LLM 的图表策略决策 JSON，格式为：
            {"chart_type": "bar|line|pie|histogram|boxplot|scatter",
             "title": "图表标题",
             "x_label": "X轴标签",
             "y_label": "Y轴标签",
             "annotations": [{"type": "peak|outlier|trend|threshold", "x": 索引, "y": 数值, "label": "标注文字"}, ...]}
            留空则自动决策
        column_name: 数据列名（用于图表标题）
        filename: 保存文件名

    Returns:
        生成图片的文件路径
    """
    settings = get_settings()
    workspace = Path(settings.tool_file_workspace)

    # 1. 解析数据（容错各种格式）
    data, labels = _safe_parse_data(data_json)
    if data is None:
        return labels  # labels 此时是错误消息 JSON

    # 2. 确定图表策略
    engine = SmartChartEngine()

    if chart_decision_json:
        # LLM 手动指定策略
        try:
            decision_dict = json.loads(chart_decision_json)
            decision = ChartDecision.from_dict(decision_dict)
        except (json.JSONDecodeError, TypeError) as e:
            return json.dumps({
                "error": f"chart_decision_json 解析失败: {e}",
                "hint": '格式: {"chart_type":"bar","title":"...","annotations":[...]}',
            }, ensure_ascii=False)
    else:
        # 自动分析
        decision = engine.analyze_and_suggest(data, labels, column_name)

    # 3. 渲染
    try:
        filepath = engine.render(labels, data, decision, filename)
        summary = {
            "status": "completed",
            "filepath": filepath,
            "chart_type": decision.chart_type,
            "title": decision.title,
            "annotations_count": len(decision.annotations),
            "annotation_details": decision.annotations,
        }
        return json.dumps(summary, ensure_ascii=False, default=str)
    except ImportError as e:
        return json.dumps({
            "error": f"缺少必要依赖: {e}",
            "hint": "请运行: pip install matplotlib numpy",
        }, ensure_ascii=False)
    except Exception as e:
        logger.exception("智能图表生成失败")
        return json.dumps({"error": str(e), "status": "failed"}, ensure_ascii=False)


def _safe_parse_data(data_json: str):
    """容错解析各种数据格式，返回 (data_list, labels_list) 或 (None, error_json)"""
    try:
        parsed = json.loads(data_json)
    except json.JSONDecodeError:
        return None, json.dumps({
            "error": "data_json 格式无效",
            "hint": "传入 JSON 数组如 [10,20,30] 或对象如 {\"A\":10,\"B\":20}",
        }, ensure_ascii=False)

    return _extract_numeric(parsed)


def _extract_numeric(parsed):
    """从任意嵌套结构提取数值列表和标签"""
    try:
        if isinstance(parsed, dict):
            return _extract_from_dict(parsed)
        elif isinstance(parsed, list):
            return _extract_from_list(parsed)
        else:
            return None, json.dumps({"error": "数据类型不支持"}, ensure_ascii=False)
    except (TypeError, ValueError):
        return None, json.dumps({"error": "数据包含非数值类型", "hint": "请确保数据只包含数字"}, ensure_ascii=False)


def _extract_from_dict(d: dict):
    """从 dict 提取：兼容 {k:v}, {k:{k:v}}, {k:[v]}"""
    if not d:
        return None, json.dumps({"error": "数据为空"}, ensure_ascii=False)

    first_val = next(iter(d.values()), None)

    # {k: [v1,v2,...]} → 取第一个列表
    if isinstance(first_val, list):
        try:
            data = [float(x) for x in first_val]
            labels = list(d.keys())
            return data, labels[:len(data)]
        except (TypeError, ValueError):
            pass

    # {k: {k2: v2}} → 多系列，取第一个
    if isinstance(first_val, dict):
        inner = first_val
        try:
            labels = list(inner.keys())
            data = [float(v) for v in inner.values()]
            return data, labels
        except (TypeError, ValueError):
            pass

    # 普通 {k: v}
    try:
        labels = list(d.keys())
        data = [float(v) for v in d.values()]
        return data, labels
    except (TypeError, ValueError):
        pass

    return None, json.dumps({"error": "无法从 dict 提取数值"}, ensure_ascii=False)


def _extract_from_list(lst: list):
    """从 list 提取：兼容 [v1,v2], [[k,v],[k,v]], [[v1],[v2]]"""
    if not lst:
        return None, json.dumps({"error": "数据为空"}, ensure_ascii=False)

    first = lst[0]

    # [[k, v], [k, v]] → 提取键值对
    if isinstance(first, list) and len(first) == 2:
        try:
            labels = [str(item[0]) for item in lst]
            data = [float(item[1]) for item in lst]
            return data, labels
        except (TypeError, ValueError, IndexError):
            pass

    # [[v1,v2,...], [v1,v2,...]] → 取第一个子列表
    if isinstance(first, list):
        try:
            data = [float(x) for x in first]
            labels = [str(i) for i in range(len(data))]
            return data, labels
        except (TypeError, ValueError):
            pass

    # 普通 [v1, v2, ...]
    try:
        data = [float(x) for x in lst]
        labels = [str(i) for i in range(len(data))]
        return data, labels
    except (TypeError, ValueError):
        pass

    return None, json.dumps({"error": "无法从 list 提取数值"}, ensure_ascii=False)
