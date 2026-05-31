"""
图表生成工具

基于 matplotlib 生成柱状图、饼图、折线图，保存为 PNG 文件到 workspace。
让 Agent 能将数据分析结果可视化。
"""
import io
import json
import logging
from pathlib import Path

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")  # 无头模式，不需要 GUI
    import matplotlib.pyplot as plt
    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    _MATPLOTLIB_AVAILABLE = False
    plt = None  # type: ignore


def _save_chart(fig, filename: str) -> str:
    """保存图表到 workspace"""
    settings = get_settings()
    workspace = Path(settings.tool_file_workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    filepath = workspace / filename
    fig.savefig(str(filepath), dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(filepath)


@tool
def create_bar_chart(data_json: str, filename: str = "chart_bar.png") -> str:
    """
    生成柱状图并保存为 PNG 文件。

    适用于：数据对比、排名展示、频率统计等。

    Args:
        data_json: JSON 格式的数据，格式为 {"标签1": 数值1, "标签2": 数值2, ...}，例如 {"Python": 30, "Java": 20, "Go": 15}
        filename: 保存的文件名，默认 chart_bar.png

    Returns:
        生成图片的文件路径
    """
    if not _MATPLOTLIB_AVAILABLE:
        return "错误：未安装 matplotlib，请运行 pip install matplotlib"

    try:
        data = json.loads(data_json)
    except json.JSONDecodeError:
        return "错误：data_json 格式无效，请传入 JSON 字符串，例如 '{\"A\":10,\"B\":20}'"

    labels = list(data.keys())
    values = list(data.values())

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#4ECDC4", "#FF6B6B", "#45B7D1", "#96CEB4", "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F"]
    bars = ax.bar(labels, values, color=colors[:len(labels)], edgecolor="white", linewidth=0.8)

    # 数值标注
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + max(values) * 0.01,
                f"{height}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("数值", fontsize=12)
    ax.set_title("柱状图", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=30 if max(len(l) for l in labels) > 5 else 0)

    path = _save_chart(fig, filename)
    return f"✅ 柱状图已生成: {filename}\n文件路径: {path}\n数据: {data_json}"


@tool
def create_pie_chart(data_json: str, filename: str = "chart_pie.png") -> str:
    """
    生成饼图并保存为 PNG 文件。

    适用于：占比分布、市场份额、成分分析等。

    Args:
        data_json: JSON 格式的数据，格式为 {"标签1": 数值1, "标签2": 数值2, ...}
        filename: 保存的文件名，默认 chart_pie.png

    Returns:
        生成图片的文件路径
    """
    if not _MATPLOTLIB_AVAILABLE:
        return "错误：未安装 matplotlib，请运行 pip install matplotlib"

    try:
        data = json.loads(data_json)
    except json.JSONDecodeError:
        return "错误：data_json 格式无效，请传入 JSON 字符串"

    labels = list(data.keys())
    values = list(data.values())

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F"]
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, autopct="%1.1f%%",
        colors=colors[:len(labels)], startangle=90,
        textprops={"fontsize": 12},
        pctdistance=0.75,
    )
    for t in autotexts:
        t.set_fontweight("bold")
        t.set_fontsize(11)

    ax.set_title("饼图", fontsize=14, fontweight="bold")

    path = _save_chart(fig, filename)
    return f"✅ 饼图已生成: {filename}\n文件路径: {path}\n数据: {data_json}"


@tool
def create_line_chart(data_json: str, filename: str = "chart_line.png") -> str:
    """
    生成折线图并保存为 PNG 文件。

    适用于：趋势分析、时间序列、变化对比等。

    Args:
        data_json: JSON 格式，支持两种格式：
            1. 单线: {"x 值1": y 值1, "x 值2": y 值2, ...}，如 {"1月": 10, "2月": 25, "3月": 15}
            2. 多线: {"系列1": {"x1": y1, ...}, "系列2": {"x1": y1, ...}}

        filename: 保存的文件名，默认 chart_line.png

    Returns:
        生成图片的文件路径
    """
    if not _MATPLOTLIB_AVAILABLE:
        return "错误：未安装 matplotlib，请运行 pip install matplotlib"

    try:
        data = json.loads(data_json)
    except json.JSONDecodeError:
        return "错误：data_json 格式无效"

    fig, ax = plt.subplots(figsize=(10, 6))

    # 判断是单线还是多线
    first_val = next(iter(data.values()), None)
    is_multi = isinstance(first_val, dict)

    if is_multi:
        for series_name, series_data in data.items():
            x = list(series_data.keys())
            y = list(series_data.values())
            ax.plot(x, y, marker="o", linewidth=2, markersize=6, label=series_name)
        ax.legend(fontsize=10)
    else:
        x = list(data.keys())
        y = list(data.values())
        ax.plot(x, y, marker="o", linewidth=2, markersize=6, color="#4ECDC4")

    ax.set_title("折线图", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=30 if max(len(str(k)) for k in list(data.keys())[:1]) > 5 else 0)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    path = _save_chart(fig, filename)
    return f"✅ 折线图已生成: {filename}\n文件路径: {path}"
