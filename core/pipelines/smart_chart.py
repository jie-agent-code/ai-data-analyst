"""
智能图表引擎

基于数据特征分析（distinctness/normality/trend），自动决定图表策略并渲染。
分离「LLM 决策」和「Python 渲染」，让 LLM 保持灵活的同时确保图表出图可控。
"""

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from agent.config import get_settings

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    _MATPLOTLIB_AVAILABLE = False
    plt = None
    np = None


# ======================== 数据模型 ========================

@dataclass
class ChartDecision:
    """图表决策：选型 + 标注策略"""
    chart_type: str  # bar / pie / line / histogram / boxplot / scatter
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    annotations: list[dict] = field(default_factory=list)
    # annotations 格式: [{"type": "peak"|"outlier"|"trend"|"threshold", "x": ..., "y": ..., "label": ...}, ...]
    extra_config: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "ChartDecision":
        return cls(
            chart_type=d.get("chart_type", "bar"),
            title=d.get("title", ""),
            x_label=d.get("x_label", ""),
            y_label=d.get("y_label", ""),
            annotations=d.get("annotations", []),
            extra_config=d.get("extra_config", {}),
        )


# ======================== 图表引擎 ========================

class SmartChartEngine:
    """
    智能图表引擎：数据特征分析 → 图表决策建议 → 渲染带标注图表。

    使用方式：
        engine = SmartChartEngine()
        decision = engine.analyze_and_suggest(data, column)
        path = engine.render(x_values, y_values, decision, filename="chart.png")
    """

    # 调色板
    PALETTE = ["#4ECDC4", "#FF6B6B", "#45B7D1", "#96CEB4", "#FFEAA7",
               "#DDA0DD", "#98D8C8", "#F7DC6F", "#E8A87C", "#C38D9E"]

    def __init__(self):
        self.settings = get_settings()
        self.workspace = Path(self.settings.tool_file_workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)

    # ==================== 数据特征分析 ====================

    def analyze_and_suggest(
        self,
        data: list[float],
        labels: Optional[list[str]] = None,
        column_name: str = "数据",
    ) -> ChartDecision:
        """
        分析数据特征，返回图表策略建议（不含渲染）。

        LLM 可在返回的建议基础上做最终决策。

        Args:
            data: 数值列表
            labels: 标签列表（可选）
            column_name: 列名

        Returns:
            ChartDecision 图表决策
        """
        if not _MATPLOTLIB_AVAILABLE:
            return ChartDecision(chart_type="bar", title=f"{column_name} - 柱状图")

        if not data or len(data) < 2:
            return ChartDecision(chart_type="bar", title=f"{column_name}（数据不足）")

        arr = np.array([float(x) for x in data if x is not None])
        if len(arr) < 2:
            return ChartDecision(chart_type="bar", title=f"{column_name}（数据不足）")

        distinctness = self._calc_distinctness(arr)
        distribution = self._calc_distribution(arr)
        trend = self._calc_trend(arr) if len(arr) >= 3 else 0

        # 决策逻辑
        if distinctness < 0.1 and len(arr) >= 3:
            # 低去重度 → 连续数值 → 直方图 或 箱线图
            chart_type = "histogram" if distribution["is_normal"] else "boxplot"
            annotations = self._build_stat_annotations(arr, distribution)
        elif trend > 0.5 and len(arr) >= 3:
            # 明显趋势 → 折线图 + 趋势线
            chart_type = "line"
            annotations = self._build_trend_annotations(arr)
        elif len(arr) <= 10 and labels:
            # 少量类别 → 柱状图
            chart_type = "bar"
            annotations = self._build_bar_annotations(arr, labels)
        else:
            chart_type = "histogram"
            annotations = self._build_stat_annotations(arr, distribution)

        return ChartDecision(
            chart_type=chart_type,
            title=f"{column_name} - {self._chart_type_label(chart_type)}",
            x_label=column_name if chart_type in ("histogram", "boxplot") else "类别",
            y_label="数值" if chart_type in ("bar", "line") else "频数",
            annotations=annotations,
        )

    def _calc_distinctness(self, arr: "np.ndarray") -> float:
        """计算数据去重度（unique/len），低值表示连续数据"""
        unique = len(set(round(v, 4) for v in arr))
        return min(unique / len(arr), 1.0)

    def _calc_distribution(self, arr: "np.ndarray") -> dict:
        """计算分布特征"""
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr))
        median_val = float(np.median(arr))

        # 简单正态性判断：偏度
        skew = 0.0
        if std_val > 0:
            skew = abs(mean_val - median_val) / std_val

        return {
            "mean": round(mean_val, 2),
            "median": round(median_val, 2),
            "std": round(std_val, 2),
            "min": round(float(np.min(arr)), 2),
            "max": round(float(np.max(arr)), 2),
            "skew_ratio": round(skew, 3),
            "is_normal": skew < 0.5,  # 偏度 < 0.5 认为近似正态
            "q1": round(float(np.percentile(arr, 25)), 2),
            "q3": round(float(np.percentile(arr, 75)), 2),
        }

    def _calc_trend(self, arr: "np.ndarray") -> float:
        """计算趋势强度（线性回归 R² 的绝对值）"""
        try:
            x = np.arange(len(arr))
            y = arr
            n = len(x)
            slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / \
                    (n * np.sum(x * x) - np.sum(x) ** 2 + 1e-10)
            intercept = (np.sum(y) - slope * np.sum(x)) / n
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-10)
            return max(0.0, float(r2))
        except Exception:
            return 0.0

    def _chart_type_label(self, chart_type: str) -> str:
        """图表类型中文标签"""
        labels = {
            "bar": "柱状图", "pie": "饼图", "line": "折线图",
            "histogram": "分布直方图", "boxplot": "箱线图", "scatter": "散点图",
        }
        return labels.get(chart_type, chart_type)

    # ==================== 标注构建 ====================

    def _build_stat_annotations(self, arr: "np.ndarray", dist: dict) -> list[dict]:
        """统计标注：均值线、中位线、异常值"""
        ann = []
        ann.append({"type": "mean", "x": 0, "y": dist["mean"], "label": f"均值={dist['mean']}"})
        ann.append({"type": "median", "x": 0, "y": dist["median"], "label": f"中位数={dist['median']}"})
        return ann

    def _build_trend_annotations(self, arr: "np.ndarray") -> list[dict]:
        """趋势标注：峰值、谷值、趋势线"""
        ann = []
        peak_idx = int(np.argmax(arr))
        valley_idx = int(np.argmin(arr))
        ann.append({"type": "peak", "x": peak_idx, "y": float(arr[peak_idx]),
                    "label": f"峰值={arr[peak_idx]:.1f}"})
        if valley_idx != peak_idx:
            ann.append({"type": "valley", "x": valley_idx, "y": float(arr[valley_idx]),
                        "label": f"谷值={arr[valley_idx]:.1f}"})
        ann.append({"type": "trend", "x": 0, "y": 0, "label": "趋势线"})
        return ann

    def _build_bar_annotations(self, arr: "np.ndarray", labels: list[str]) -> list[dict]:
        """柱状图标注：最大值、最小值"""
        ann = []
        if len(arr) < 2:
            return ann
        max_idx = int(np.argmax(arr))
        ann.append({"type": "peak", "x": max_idx, "y": float(arr[max_idx]),
                    "label": f"最高: {labels[max_idx] if max_idx < len(labels) else max_idx} ({arr[max_idx]:.1f})"})
        return ann

    # ==================== 图表渲染 ====================

    def render(
        self,
        x_values: list,
        y_values: list[float],
        decision: ChartDecision,
        filename: str = "smart_chart.png",
    ) -> str:
        """
        根据 ChartDecision 渲染带标注的图表。

        Args:
            x_values: X 轴数据（标签或数值）
            y_values: Y 轴数据
            decision: ChartDecision 图表决策
            filename: 保存文件名

        Returns:
            生成的图片文件路径
        """
        if not _MATPLOTLIB_AVAILABLE:
            raise ImportError("请安装 matplotlib: pip install matplotlib")

        fig, ax = plt.subplots(figsize=(10, 6))

        chart_type = decision.chart_type
        annotations = decision.annotations

        try:
            if chart_type == "bar":
                self._render_bar(ax, x_values, y_values, decision)
            elif chart_type == "line":
                self._render_line(ax, x_values, y_values, decision)
            elif chart_type == "pie":
                self._render_pie(ax, x_values, y_values, decision)
            elif chart_type == "histogram":
                self._render_histogram(ax, y_values, decision)
            elif chart_type == "boxplot":
                self._render_boxplot(ax, y_values, decision)
            else:
                self._render_bar(ax, x_values, y_values, decision)

            # 通用标注
            self._apply_annotations(ax, annotations, x_values, y_values)

            # 样式
            ax.set_title(decision.title, fontsize=14, fontweight="bold")
            if decision.x_label and chart_type not in ("pie",):
                ax.set_xlabel(decision.x_label, fontsize=11)
            if decision.y_label and chart_type not in ("pie",):
                ax.set_ylabel(decision.y_label, fontsize=11)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if chart_type not in ("pie",):
                ax.grid(axis="y", linestyle="--", alpha=0.3)

            fig.tight_layout()
        except Exception as e:
            plt.close(fig)
            raise RuntimeError(f"图表渲染失败: {e}")

        # 保存
        filepath = self.workspace / filename
        try:
            fig.savefig(str(filepath), dpi=120, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)

        logger.info("智能图表已生成: %s (类型=%s, 标注数=%d)", filepath, chart_type, len(annotations))
        return str(filepath)

    # ==================== 图表类型渲染 ====================

    def _render_bar(self, ax, x_values, y_values, decision: ChartDecision):
        colors = self.PALETTE[:len(y_values)]
        bars = ax.bar(x_values, y_values, color=colors, edgecolor="white", linewidth=0.8)
        # 数值标注
        for bar, val in zip(bars, y_values):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + max(y_values) * 0.01,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        if max(len(str(x)) for x in x_values) > 6:
            ax.tick_params(axis="x", rotation=30)

    def _render_line(self, ax, x_values, y_values, decision: ChartDecision):
        ax.plot(x_values, y_values, marker="o", linewidth=2, markersize=6, color=self.PALETTE[0])
        # 趋势线（如果标注中有 trend）
        has_trend = any(a.get("type") == "trend" for a in decision.annotations)
        if has_trend and len(y_values) > 2:
            try:
                xi = np.arange(len(y_values))
                z = np.polyfit(xi, y_values, 1)
                p = np.poly1d(z)
                ax.plot(x_values, p(xi), "--", color=self.PALETTE[1], alpha=0.5, linewidth=1.5)
            except Exception:
                pass
        if max(len(str(x)) for x in x_values) > 8:
            ax.tick_params(axis="x", rotation=30)

    def _render_pie(self, ax, x_values, y_values, decision: ChartDecision):
        wedges, texts, autotexts = ax.pie(
            y_values, labels=x_values, autopct="%1.1f%%",
            colors=self.PALETTE[:len(y_values)], startangle=90,
            textprops={"fontsize": 11},
        )
        for t in autotexts:
            t.set_fontweight("bold")
            t.set_fontsize(10)

    def _render_histogram(self, ax, y_values, decision: ChartDecision):
        bins = min(20, max(5, int(math.sqrt(len(y_values)))))
        ax.hist(y_values, bins=bins, color=self.PALETTE[0], edgecolor="white", alpha=0.8)

    def _render_boxplot(self, ax, y_values, decision: ChartDecision):
        bp = ax.boxplot(y_values, vert=True, patch_artist=True,
                        boxprops=dict(facecolor=self.PALETTE[0], alpha=0.6),
                        medianprops=dict(color="#FF6B6B", linewidth=2))

    # ==================== 标注渲染 ====================

    def _apply_annotations(self, ax, annotations: list[dict], x_values, y_values):
        """应用标注到图表"""
        if not annotations:
            return

        for ann in annotations:
            ann_type = ann.get("type", "")
            try:
                if ann_type in ("peak", "valley"):
                    self._annotate_point(ax, ann, x_values, y_values, ann_type == "peak")
                elif ann_type == "mean":
                    self._annotate_horizontal(ax, ann, "均值", "#45B7D1")
                elif ann_type == "median":
                    self._annotate_horizontal(ax, ann, "中位数", "#96CEB4")
                elif ann_type == "outlier":
                    self._annotate_point(ax, ann, x_values, y_values, False)
                elif ann_type == "threshold":
                    self._annotate_horizontal(ax, ann, "阈值", "#E8A87C")
            except Exception as e:
                logger.debug("标注失败: %s: %s", ann_type, e)

    def _annotate_point(self, ax, ann: dict, x_values, y_values, is_peak: bool):
        """标注数据点（峰值/谷值/异常值）"""
        idx = ann.get("x", 0)
        val = ann.get("y", 0)
        label = ann.get("label", "")

        # 找到 x 位置
        if isinstance(idx, int) and 0 <= idx < len(x_values):
            x_pos = x_values[idx]
        elif isinstance(x_values, list) and not isinstance(x_values[0], (int, float)):
            x_pos = x_values[min(int(idx), len(x_values) - 1)]
        else:
            x_pos = idx

        color = "#FF6B6B" if is_peak else "#4ECDC4"
        ax.annotate(
            label, xy=(x_pos, val), xytext=(0, 15 if is_peak else -20),
            textcoords="offset points",
            fontsize=9, fontweight="bold", color=color,
            ha="center",
            arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
        )

    def _annotate_horizontal(self, ax, ann: dict, name: str, color: str):
        """标注水平参考线"""
        val = ann.get("y", 0)
        label = ann.get("label", f"{name}={val}")

        xlim = ax.get_xlim()
        ax.axhline(y=val, color=color, linestyle="--", alpha=0.6, linewidth=1)
        ax.text(xlim[1] * 0.98, val, label, fontsize=8, color=color,
                ha="right", va="bottom", fontweight="bold")


# 便捷函数
def suggest_chart(data: list[float], labels: list[str] = None, column: str = "数据") -> ChartDecision:
    """快捷获取图表策略建议"""
    return SmartChartEngine().analyze_and_suggest(data, labels, column)


def render_smart_chart(
    x_values: list,
    y_values: list[float],
    decision: ChartDecision,
    filename: str = "smart_chart.png",
) -> str:
    """快捷渲染智能图表"""
    return SmartChartEngine().render(x_values, y_values, decision, filename)
