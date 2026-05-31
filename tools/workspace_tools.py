"""
工作区扫描工具

轻量工具：启动时扫描 workspace 目录，告诉 Agent 找到了哪些数据文件。
"""

import json
import logging
from pathlib import Path
from datetime import datetime

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)


@tool
def scan_workspace() -> str:
    """
    扫描 workspace 目录，列出所有可用文件（CSV/Excel/PDF/图片等）。

    用于 Agent 启动时了解可用的数据资产，主动引导用户分析。

    Returns:
        JSON 格式，包含文件分类和简短描述
    """
    settings = get_settings()
    ws = Path(settings.tool_file_workspace)
    if not ws.exists():
        return json.dumps({"message": "workspace 目录不存在"}, ensure_ascii=False)

    files = list(ws.iterdir())
    data_files = []
    report_files = []
    image_files = []
    other_files = []

    for f in files:
        if f.name.startswith(".") or f.name.startswith("_"):
            continue
        if f.is_dir():
            continue
        suffix = f.suffix.lower()
        size_kb = f.stat().st_size / 1024
        info = {"name": f.name, "size_kb": round(size_kb, 1)}

        if suffix in (".csv", ".xlsx", ".xls"):
            info["type"] = "data"
            data_files.append(info)
        elif suffix in (".pdf", ".docx"):
            info["type"] = "report"
            report_files.append(info)
        elif suffix in (".png", ".jpg", ".jpeg", ".gif", ".svg"):
            info["type"] = "image"
            image_files.append(info)
        else:
            info["type"] = "other"
            other_files.append(info)

    result = {
        "workspace": str(ws),
        "total_files": len(files),
        "data_files": data_files,
        "report_files": report_files,
        "image_files": image_files,
        "other_files": other_files,
    }

    # 生成自然语言建议
    hints = _generate_hints(data_files, report_files)
    result["hints"] = hints

    return json.dumps(result, ensure_ascii=False, default=str)


def _generate_hints(data_files: list, report_files: list) -> list[str]:
    """根据扫描结果生成自然语言建议"""
    hints = []
    data_count = len(data_files)
    report_count = len(report_files)

    if data_count > 0:
        names = ", ".join(f['name'] for f in data_files[:3])
        hints.append(f"📊 发现 {data_count} 个数据文件：{names}")

        if any("sales" in f['name'].lower() for f in data_files):
            hints.append("可以分析销售数据，看看趋势和异常")
        elif any("price" in f['name'].lower() or "价格" in f['name'] for f in data_files):
            hints.append("可以看看价格分布和对比")
        else:
            hints.append("想先分析哪个文件？试试说「分析 XXX」")

    if report_count > 0:
        names = ", ".join(f['name'] for f in report_files[:3])
        hints.append(f"📄 已有 {report_count} 份报告：{names}")

    if data_count == 0 and report_count == 0:
        hints.append("工作区还是空的，上传一份 CSV 或 Excel 文件，我来帮你分析")

    return hints
