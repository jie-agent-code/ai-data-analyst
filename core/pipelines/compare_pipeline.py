"""
数据对比流水线：加载 → 对齐 → 计算差异 → 生成图表 → 报告
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from agent.config import get_settings
from agent.core.pipelines.file_loader import FileLoader

logger = logging.getLogger(__name__)


class ComparePipeline:
    """数据对比流水线"""

    def __init__(self):
        self.settings = get_settings()
        self.workspace = Path(self.settings.tool_file_workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.loader = FileLoader()

    def compare(
        self,
        file_a: str,
        file_b: str,
        threshold: float = 10.0,
    ) -> dict:
        """
        对比两份文件，自动识别差异。

        Args:
            file_a: 文件A路径
            file_b: 文件B路径
            threshold: 变化阈值（%），超过高亮

        Returns:
            对比结果字典
        """
        # 1. 加载
        logger.info("加载文件A: %s", file_a)
        df_a_raw = self.loader.load(file_a)
        logger.info("加载文件B: %s", file_b)
        df_b_raw = self.loader.load(file_b)

        # 2. 提取数值
        df_a = FileLoader.extract_numeric_columns(df_a_raw)
        df_b = FileLoader.extract_numeric_columns(df_b_raw)

        result: dict[str, Any] = {
            "status": "completed",
            "file_a": file_a,
            "file_b": file_b,
            "shape_a": {"rows": len(df_a), "cols": len(df_a.columns)},
            "shape_b": {"rows": len(df_b), "cols": len(df_b.columns)},
        }

        # 3. 列名对齐
        aligned_a, aligned_b, alignment = self._align_columns(df_a, df_b, threshold)
        result["alignment"] = alignment
        result["aligned_columns"] = len(aligned_a.columns) if aligned_a is not None else 0

        # 4. 差异计算
        if aligned_a is not None and aligned_b is not None:
            diff_data = self._calculate_diff(aligned_a, aligned_b, threshold)
            result["differences"] = diff_data["items"]
            result["highlighted_count"] = diff_data["highlighted"]

            # 5. 对比图表
            charts = self._generate_comparison_charts(diff_data["items"], file_a, file_b)
            result["charts"] = charts
        else:
            result["differences"] = []
            result["highlighted_count"] = 0
            result["charts"] = []

        return result

    def _align_columns(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        threshold: float = 10.0,
    ) -> tuple:
        """
        列名智能对齐。

        策略：
        1. 完美匹配
        2. 模糊匹配（用 difflib 相似度）
        3. 按位置对齐（列数相同时）
        """
        import difflib

        cols_a = list(df_a.columns)
        cols_b = list(df_b.columns)
        alignment = {"matched": [], "only_in_a": [], "only_in_b": []}

        # 完美匹配
        common_raw = list(set(cols_a) & set(cols_b))
        alignment["matched"] = common_raw

        only_a = [c for c in cols_a if c not in common_raw]
        only_b = [c for c in cols_b if c not in common_raw]

        # 模糊匹配：用相似度配对
        used_b = set()
        for ca in only_a[:]:
            best_match = None
            best_score = 0
            for cb in only_b:
                if cb in used_b:
                    continue
                score = difflib.SequenceMatcher(None, ca.lower(), cb.lower()).ratio()
                if score > 0.6 and score > best_score:
                    best_score = score
                    best_match = cb

            if best_match:
                # 重命名对齐
                df_b = df_b.rename(columns={best_match: ca})
                alignment["matched"].append(f"{ca} ≈ {best_match} (相似度 {best_score:.0%})")
                used_b.add(best_match)
                only_a.remove(ca)

        alignment["only_in_a"] = only_a
        alignment["only_in_b"] = [c for c in only_b if c not in used_b]

        if alignment["matched"]:
            common_cols = [c for c in cols_a if c in alignment["matched"] or any(c in m for m in alignment["matched"])]
            return df_a[common_cols], df_b[[c for c in df_b.columns if c in common_cols]], alignment

        return None, None, alignment

    def _calculate_diff(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        threshold: float = 10.0,
    ) -> dict:
        """逐列计算差异"""
        items = []
        highlighted = 0

        for col in df_a.columns:
            series_a = pd.to_numeric(df_a[col], errors="coerce")
            series_b = pd.to_numeric(df_b[col], errors="coerce")

            # 非数值列做逐行文本对比
            if series_a.isna().all() or series_b.isna().all():
                text_items = self._compare_text_column(df_a[col], df_b[col], col, threshold)
                items.extend(text_items)
                highlighted += sum(1 for i in text_items if i["highlight"])
                continue

            # 数值列：聚合统计对比
            mean_a = float(series_a.mean())
            mean_b = float(series_b.mean())
            sum_a = float(series_a.sum())
            sum_b = float(series_b.sum())

            if mean_a != 0:
                pct = ((mean_b - mean_a) / abs(mean_a)) * 100
            else:
                pct = 0

            is_highlight = abs(pct) >= threshold

            direction = "↑" if pct > 0 else ("↓" if pct < 0 else "→")
            color = "🔴" if pct > threshold else ("🟢" if pct < -threshold else "⚪")

            items.append({
                "column": col,
                "mean_a": round(mean_a, 2),
                "mean_b": round(mean_b, 2),
                "sum_a": round(sum_a, 2),
                "sum_b": round(sum_b, 2),
                "change_pct": round(pct, 1),
                "direction": direction,
                "highlight": is_highlight,
                "tag": f"{color} {direction} " + ("⚠️ 显著变化" if is_highlight else "→ 变化不大"),
            })

            if is_highlight:
                highlighted += 1

        return {"items": items, "highlighted": highlighted}

    def _compare_text_column(
        self,
        col_a: pd.Series,
        col_b: pd.Series,
        col_name: str,
        threshold: float,
    ) -> list[dict]:
        """文本列对比：标记变化量"""
        set_a = set(col_a.dropna().astype(str))
        set_b = set(col_b.dropna().astype(str))
        added = set_b - set_a
        removed = set_a - set_b
        total = len(set_a | set_b)

        if total == 0:
            return []

        pct = (len(added) + len(removed)) / total * 100
        return [{
            "column": col_name + " (文本)",
            "note": f"新增 {len(added)} 项, 删除 {len(removed)} 项, 变化 {pct:.1f}%",
            "direction": "↔",
            "highlight": pct >= threshold,
            "tag": "🔴 ⚠️ 文本有显著变化" if pct >= threshold else "→ 文本基本一致",
        }]

    def _generate_comparison_charts(
        self,
        diff_items: list[dict],
        file_a: str,
        file_b: str,
    ) -> list[str]:
        """生成对比柱状图"""
        numeric_items = [d for d in diff_items if "mean_a" in d and d.get("highlight")]

        if not numeric_items:
            return []

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return []

        name_a = Path(file_a).stem[:15]
        name_b = Path(file_b).stem[:15]

        charts = []
        items_to_plot = numeric_items[:6]

        filename = f"compare_{name_a}_vs_{name_b}.png"
        filepath = self.workspace / filename

        fig, ax = plt.subplots(figsize=(10, max(5, len(items_to_plot) * 0.8)))

        labels = [it["column"][:12] for it in items_to_plot]
        vals_a = [it["mean_a"] for it in items_to_plot]
        vals_b = [it["mean_b"] for it in items_to_plot]

        x = range(len(labels))
        width = 0.35
        bars_a = ax.bar([i - width/2 for i in x], vals_a, width, label=name_a, color="#4ECDC4")
        bars_b = ax.bar([i + width/2 for i in x], vals_b, width, label=name_b, color="#FF6B6B")

        # 标注变化百分比
        for i, it in enumerate(items_to_plot):
            pct = it.get("change_pct", 0)
            color = "red" if abs(pct) >= 10 else "gray"
            ax.annotate(f"{pct:+.1f}%", (i, max(vals_a[i], vals_b[i])),
                        ha="center", fontsize=9, color=color, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("均值")
        ax.set_title(f"数据对比: {name_a} vs {name_b}\n变化 ≥10% 高亮标注")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        fig.savefig(str(filepath), dpi=120, bbox_inches="tight")
        plt.close(fig)

        charts.append(str(filepath))
        return charts
