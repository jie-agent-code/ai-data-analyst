"""
测试重试机制 — 指数退避、耗尽兜底、首次成功零等待
"""
import asyncio

import pytest

from agent.core.retry import retry_async


class TestRetryAsync:
    """测试 retry_async 函数"""

    async def test_retry_succeeds_on_third_attempt(self):
        """前 2 次失败，第 3 次成功 → 应返回结果"""
        call_count = [0]

        async def flaky_func(x: int) -> int:
            call_count[0] += 1
            if call_count[0] < 3:
                raise ConnectionError(f"第 {call_count[0]} 次失败")
            return x * 2

        # 用已知的小延迟避免测试太慢
        result = await retry_async(
            flaky_func, 5,
            max_retries=3, base_delay=0.01, max_delay=0.1,
            tool_name="flaky_test",
        )
        assert result == 10  # 5 * 2
        assert call_count[0] == 3  # 前 2 次失败 + 第 3 次成功

    async def test_retry_exhausted_raises(self):
        """全部重试耗尽后应抛出原始异常"""
        async def always_fails() -> str:
            raise TimeoutError("永远失败")

        with pytest.raises(TimeoutError, match="永远失败"):
            await retry_async(
                always_fails,
                max_retries=2, base_delay=0.01, max_delay=0.1,
                tool_name="always_fails_test",
            )

    async def test_retry_no_retry_on_success(self):
        """首次成功不触发任何重试等待"""
        call_count = [0]

        async def works_first_time(x: str) -> str:
            call_count[0] += 1
            return f"OK: {x}"

        result = await retry_async(
            works_first_time, "hello",
            max_retries=3, base_delay=0.01, max_delay=0.1,
            tool_name="no_retry_test",
        )
        assert result == "OK: hello"
        assert call_count[0] == 1  # 只调了一次，没有重试

    async def test_retry_respects_max_retries_zero(self):
        """max_retries=0 表示不重试，直接抛异常"""
        async def fails_once() -> int:
            raise ValueError("一次就挂")

        with pytest.raises(ValueError, match="一次就挂"):
            await retry_async(
                fails_once,
                max_retries=0, base_delay=0.01, max_delay=0.1,
                tool_name="zero_retry_test",
            )
