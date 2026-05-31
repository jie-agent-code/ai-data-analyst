"""
数据分析流水线：加载 → 统计 → 异常检测 → 可视化
"""

import json
import logging
from pathlib import Path
from typing import Any

from agent.config import get_settings

logger = logging.getLogger(__name__)


class DataPipeline:
    """数据分析流水线 —— CSV/Excel 加载、统计、图表全流程"""

    def __init__(self):
        self.settings = get_settings()
        self.workspace = Path(self.settings.tool_file_workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def analyze(self, file_path: str, analysis_type: str = "full") -> dict:
        """
        加载并分析 CSV/Excel 文件。

        Args:
            file_path: 文件绝对路径
            analysis_type: full / basic / outliers

        Returns:
            结构化分析结果
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("请安装 pandas: pip install pandas")

        # 1. 加载数据
        df = self._load_data(file_path)

        if df.empty:
            return {"error": "文件为空或无法解析", "status": "failed"}

        result: dict[str, Any] = {
            "status": "completed",
            "file": file_path,
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": list(df.columns),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
        }

        # 2. 基础统计
        if analysis_type in ("full", "basic"):
            result["statistics"] = self._describe(df)

        # 3. 异常检测
        if analysis_type in ("full", "outliers"):
            result["outliers"] = self._detect_outliers(df)

        # 4. 相关性分析
        if analysis_type == "full":
            result["correlations"] = self._analyze_correlations(df)

        # 5. 生成图表
        charts = self._generate_charts(df, file_path)
        if charts:
            result["charts"] = charts

        return result

    def _load_data(self, file_path: str) -> "pd.DataFrame":  # type: ignore
        """加载 CSV 或 Excel 文件"""
        import pandas as pd

        path = Path(file_path)
        ext = path.suffix.lower()

        if ext == ".csv":
            return pd.read_csv(file_path)
        elif ext in (".xlsx", ".xls"):
            return pd.read_excel(file_path, engine="openpyxl")
        else:
            raise ValueError(f"不支持的文件格式: {ext}（仅支持 .csv / .xlsx / .xls）")

    def _describe(self, df: "pd.DataFrame") -> dict:  # type: ignore
        """基础描述统计"""
        stats = {}
        numeric_cols = df.select_dtypes(include=["number"]).columns

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue
            stats[col] = {
                "count": int(len(series)),
                "mean": round(float(series.mean()), 2),
                "median": round(float(series.median()), 2),
                "std": round(float(series.std()), 2),
                "min": round(float(series.min()), 2),
                "max": round(float(series.max()), 2),
                "missing": int(df[col].isna().sum()),
            }

        return stats

    def _detect_outliers(self, df: "pd.DataFrame") -> dict:  # type: ignore
        """IQR 方法异常值检测"""
        outliers = {}
        numeric_cols = df.select_dtypes(include=["number"]).columns

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 4:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (series < lower) | (series > upper)
            count = int(outlier_mask.sum())
            if count > 0:
                outliers[col] = {
                    "count": count,
                    "percentage": round(count / len(series) * 100, 1),
                    "range": f"[{round(float(lower), 2)}, {round(float(upper), 2)}]",
                }

        return outliers

    def _analyze_correlations(self, df: "pd.DataFrame") -> list[dict]:  # type: ignore
        """数值列相关性分析（Top 5 高相关对）"""
        numeric_df = df.select_dtypes(include=["number"])
        if numeric_df.shape[1] < 2:
            return []

        corr_matrix = numeric_df.corr()
        pairs = []
        cols = list(corr_matrix.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr_matrix.iloc[i, j]
                pairs.append({
                    "col_a": cols[i],
                    "col_b": cols[j],
                    "correlation": round(float(val), 3),
                })

        pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
        return pairs[:5]

    def _generate_charts(self, df: "pd.DataFrame", file_path: str) -> list[str]:  # type: ignore
        """为数值列自动生成图表"""
        charts = []
        numeric_cols = list(df.select_dtypes(include=["number"]).columns)[:5]

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 2:
                continue

            filename = f"chart_{Path(file_path).stem}_{col}.png"
            filepath = self.workspace / filename

            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

                # 直方图
                ax1.hist(series, bins=20, color="#4ECDC4", edgecolor="white")
                ax1.set_title(f"{col} - 分布")
                ax1.set_xlabel(col)

                # 箱线图
                ax2.boxplot(series, vert=True)
                ax2.set_title(f"{col} - 箱线图")
                ax2.set_ylabel(col)

                fig.tight_layout()
                fig.savefig(str(filepath), dpi=100, bbox_inches="tight")
                plt.close(fig)

                charts.append(str(filepath))
            except Exception as e:
                logger.warning("图表生成失败 (%s): %s", col, e)

        return charts
