"""
指数退避重试工具

为工具调用层提供自动恢复能力：偶发性网络抖动或 API 瞬时故障
不会直接阻断 Agent 执行流程，而是按指数递增间隔重试。
"""

import asyncio
import logging
from typing import Any, Awaitable, Callable, TypeVar

from agent.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def retry_async(
    coro_func: Callable[..., Awaitable[T]],
    *args: Any,
    max_retries: int | None = None,
    base_delay: float | None = None,
    max_delay: float | None = None,
    backoff_factor: float = 2.0,
    tool_name: str = "",
    **kwargs: Any,
) -> T:
    """
    指数退避重试执行异步协程。

    - 第 1 次尝试（attempt=0）直接执行，不等待
    - 第 N 次重试等待 delay = min(base_delay * backoff_factor^(N-1), max_delay)
    - 全部重试耗尽后抛出原始异常

    Args:
        coro_func: 要重试的异步函数（未调用，传入函数本身）
        *args: 传给 coro_func 的位置参数
        max_retries: 最大重试次数（None 时从配置读取，默认 3）
        base_delay: 基础延迟秒数（None 时从配置读取，默认 1.0）
        max_delay: 最大延迟上限秒数（None 时从配置读取，默认 30.0）
        backoff_factor: 退避乘法因子，默认 2.0
        tool_name: 工具名称（用于日志标识）
        **kwargs: 传给 coro_func 的关键字参数

    Returns:
        coro_func 的返回值

    Raises:
        原始异常（重试耗尽后）
    """
    settings = get_settings()
    max_retries = max_retries if max_retries is not None else settings.tool_max_retries
    base_delay = base_delay if base_delay is not None else settings.tool_retry_base_delay
    max_delay = max_delay if max_delay is not None else settings.tool_retry_max_delay

    last_exception: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            result = await coro_func(*args, **kwargs)
            if attempt > 0:
                logger.info("重试成功: %s (第 %d 次尝试)", tool_name, attempt + 1)
            return result
        except Exception as e:
            last_exception = e
            if attempt < max_retries:
                delay = min(base_delay * (backoff_factor ** attempt), max_delay)
                logger.warning(
                    "%s 第 %d/%d 次重试，等待 %.1fs (错误: %s)",
                    tool_name, attempt + 1, max_retries, delay, str(e)[:120],
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    "%s 重试耗尽 (%d 次)，最终错误: %s",
                    tool_name, max_retries, str(e)[:200],
                )

    # 理论上不会走到这里，但让类型检查器满意
    assert last_exception is not None
    raise last_exception
