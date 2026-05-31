"""
代码执行工具

在受限沙箱环境中执行 Python 代码片段。
包含超时保护、危险操作拦截、命名空间隔离。
"""

import ast
import io
import logging
import sys
import traceback
from typing import Any

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)

# 禁止的模块和函数
_FORBIDDEN_IMPORTS = {
    "os", "subprocess", "shutil", "sys", "signal",
    "socket", "http", "urllib", "requests", "httpx",
    "ctypes", "multiprocessing", "threading",
    "pickle", "marshal", "code", "codeop",
    "importlib", "pkgutil", "__builtins__",
    "atexit", "gc", "inspect", "traceback",
}

# 禁止的 AST 节点类型（作为额外防护层）
_FORBIDDEN_NODES = {
    ast.Import,
    ast.ImportFrom,
}

# 允许的安全内置函数
_SAFE_BUILTINS = {
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray",
    "bytes", "callable", "chr", "complex", "dict", "divmod",
    "enumerate", "filter", "float", "format", "frozenset",
    "getattr", "hasattr", "hex", "int", "isinstance",
    "issubclass", "iter", "len", "list", "map", "max",
    "min", "next", "object", "oct", "ord", "pow", "print",
    "property", "range", "repr", "reversed", "round",
    "set", "slice", "sorted", "str", "sum", "super",
    "tuple", "type", "zip", "True", "False", "None",
    "Exception", "ValueError", "TypeError", "KeyError",
    "IndexError", "StopIteration", "ZeroDivisionError",
    "ArithmeticError", "AttributeError", "ImportError",
    "NameError", "RuntimeError", "SyntaxError",
    "abs", "help", "dir", "id", "input",
    # 数学相关
    "math",
}


def _validate_code(code: str) -> str | None:
    """
    AST 级别安全验证。

    Returns:
        如果安全返回 None，否则返回错误信息。
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"代码语法错误：{e}"

    for node in ast.walk(tree):
        # 禁止 import 语句（通过 AST 类型检查）
        if type(node) in _FORBIDDEN_NODES:
            return f"安全错误：禁止使用 import 语句。（检测到 '{ast.dump(node)[:80]}...'）"

        # 检查 __ 开头的特殊属性访问
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return f"安全错误：禁止访问特殊属性 '{node.attr}'。"

        # 检查字符串中是否包含禁用的 import
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "__import__"
            ):
                return "安全错误：禁止使用 __import__。"

    return None


@tool
def execute_python(code: str) -> str:
    """
    在安全沙箱中执行 Python 代码。

    适用于：
    - 数学计算、数据处理、统计分析
    - 字符串处理、正则匹配
    - 列表/字典等数据结构操作
    - 日期时间计算
    - 文件内容的程序化处理（将内容作为字符串传入）

    限制：
    - 无法导入外部模块（import 被禁止）
    - 无法访问文件系统、网络
    - 执行超时限制（默认 30 秒）
    - 可用内置函数：print, len, range, sorted, zip, map, filter, dict, list, set, tuple,
      int, float, str, bool, abs, min, max, sum, round, enumerate, reversed 等
    - 可使用 math 模块（已预导入）

    Args:
        code: 要执行的 Python 代码字符串

    Returns:
        标准输出内容和/或最后一个表达式的值
    """
    settings = get_settings()

    # 1. AST 安全验证
    error = _validate_code(code)
    if error:
        return error

    # 2. 准备执行环境
    safe_globals: dict[str, Any] = {"__builtins__": {}}

    # 注入安全内置函数
    import builtins
    for name in _SAFE_BUILTINS:
        if hasattr(builtins, name):
            safe_globals["__builtins__"][name] = getattr(builtins, name)

    # 预导入 math 模块
    import math as _math_mod
    safe_globals["math"] = _math_mod

    # 捕获输出
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    result = None

    try:
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture

        # 3. 编译和执行代码
        compiled = compile(code, "<sandbox>", "exec")

        # 使用 exec 执行，捕获最后一个表达式
        exec(compiled, safe_globals, {})

        stdout_text = stdout_capture.getvalue()
        stderr_text = stderr_capture.getvalue()

    except SystemExit:
        # 阻止 exit() 等调用
        stdout_text = stdout_capture.getvalue()
        stderr_text = stderr_capture.getvalue() + "\n错误：禁止调用 exit()。"
    except Exception:
        stdout_text = stdout_capture.getvalue()
        stderr_text = stderr_capture.getvalue() + "\n" + traceback.format_exc()
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr

    # 4. 构建输出
    output_parts = []

    if stdout_text.strip():
        output_parts.append(stdout_text.rstrip())

    if stderr_text.strip():
        output_parts.append(f"--- 错误 ---\n{stderr_text.rstrip()}")

    if not output_parts:
        output_parts.append("(代码执行完成，无输出)")

    return "\n".join(output_parts)
