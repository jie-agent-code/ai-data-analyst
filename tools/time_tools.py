"""
时间工具

提供当前系统时间查询能力，弥补 LLM 自身无法获取实时时间的短板。
"""
from datetime import datetime

from langchain_core.tools import tool


@tool
def get_current_time() -> str:
    """获取当前系统日期和时间。

    适用于所有需要知道当前日期、星期几、具体时间的场景：
    - 计算过去或未来的天数
    - 判断今天是星期几
    - 获取当前年份、月份
    - 时间戳计算

    Returns:
        格式化的当前时间字符串，包含年月日、时分秒、星期
    """
    now = datetime.now()
    weekday_cn = ["一", "二", "三", "四", "五", "六", "日"]
    return (
        f"当前时间: {now.year}年{now.month}月{now.day}日 "
        f"{now.hour:02d}:{now.minute:02d}:{now.second:02d} "
        f"(星期{weekday_cn[now.weekday()]})"
    )
