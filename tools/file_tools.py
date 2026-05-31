"""
文件操作工具集

提供安全的文件读写和目录列表能力。
使用 LangChain @tool 装饰器注册，自动生成 JSON Schema。
包含路径穿越防护和工作目录边界校验。
"""

import os
from pathlib import Path

from langchain_core.tools import tool

from agent.config import get_settings


def _safe_resolve(path: str) -> Path:
    """
    安全解析路径，防止路径穿越攻击。

    - 将相对路径基于配置的工作目录解析为绝对路径
    - 检查解析后的路径是否在工作目录范围内
    - 对于绝对路径，仍然校验是否在工作目录内
    """
    settings = get_settings()
    workspace = Path(settings.tool_file_workspace).resolve()

    # 确保工作目录存在
    workspace.mkdir(parents=True, exist_ok=True)

    target = Path(path)
    if not target.is_absolute():
        target = workspace / target

    # resolve() 会处理 .. 和符号链接
    resolved = target.resolve()

    # 检查是否在工作目录内
    try:
        resolved.relative_to(workspace)
    except ValueError:
        raise ValueError(
            f"安全错误：路径 '{path}' 超出了工作目录 '{workspace}' 的范围。\n"
            f"只能访问工作目录内的文件。"
        )

    return resolved


@tool
def read_file(file_path: str, encoding: str = "utf-8") -> str:
    """
    读取指定文件的内容。

    非常适合读取文本文件、源代码、配置文件、日志等。
    如果需要查看文件内容分析数据，优先使用此工具。

    Args:
        file_path: 文件路径（相对于工作目录或绝对路径）
        encoding: 文件编码，默认为 utf-8

    Returns:
        文件内容字符串；如果文件不存在或编码错误返回错误信息
    """
    try:
        target = _safe_resolve(file_path)

        if not target.exists():
            return f"错误：文件 '{file_path}' 不存在。"

        if not target.is_file():
            return f"错误：'{file_path}' 不是一个文件。"

        # 限制文件大小（10MB）
        size = target.stat().st_size
        if size > 10 * 1024 * 1024:
            return f"错误：文件 '{file_path}' 大小为 {size / 1024 / 1024:.1f}MB，超过了 10MB 的限制。"

        content = target.read_text(encoding=encoding)
        return content

    except ValueError as e:
        return str(e)
    except UnicodeDecodeError:
        return f"错误：无法以 {encoding} 编码读取文件 '{file_path}'，请尝试其他编码。"
    except PermissionError:
        return f"错误：没有权限读取文件 '{file_path}'。"
    except Exception as e:
        return f"读取文件时发生错误：{e}"


@tool
def write_file(file_path: str, content: str, encoding: str = "utf-8") -> str:
    """
    将内容写入指定文件（创建新文件或覆盖已有文件）。

    用于保存代码、配置文件、笔记、JSON 数据等。
    如需追加而非覆盖，请先使用 read_file 读取原内容再写入。

    Args:
        file_path: 文件路径（相对于工作目录或绝对路径）
        content: 要写入的内容
        encoding: 文件编码，默认为 utf-8

    Returns:
        操作结果信息
    """
    try:
        target = _safe_resolve(file_path)

        # 确保父目录存在
        target.parent.mkdir(parents=True, exist_ok=True)

        target.write_text(content, encoding=encoding)

        size = target.stat().st_size
        return f"成功写入文件 '{file_path}'，{size} 字节。路径：{target}"

    except ValueError as e:
        return str(e)
    except PermissionError:
        return f"错误：没有权限写入文件 '{file_path}'。"
    except Exception as e:
        return f"写入文件时发生错误：{e}"


@tool
def list_directory(directory: str = ".") -> str:
    """
    列出指定目录下的所有文件和子目录。

    用于了解项目结构、查找文件、探索目录内容。

    Args:
        directory: 目录路径，默认为当前工作目录（".")

    Returns:
        目录内容列表，包含文件大小和类型标记
    """
    try:
        target = _safe_resolve(directory)

        if not target.exists():
            return f"错误：目录 '{directory}' 不存在。"

        if not target.is_dir():
            return f"错误：'{directory}' 不是一个目录。"

        items = sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))

        if not items:
            return f"目录 '{directory}' 为空。"

        lines = [f"📁 {directory}/  ({len(items)} 项)\n"]
        for item in items:
            if item.is_dir():
                lines.append(f"  📁 {item.name}/")
            else:
                size = item.stat().st_size
                if size < 1024:
                    size_str = f"{size} B"
                elif size < 1024 * 1024:
                    size_str = f"{size / 1024:.1f} KB"
                else:
                    size_str = f"{size / 1024 / 1024:.1f} MB"
                lines.append(f"  📄 {item.name}  ({size_str})")

        return "\n".join(lines)

    except ValueError as e:
        return str(e)
    except PermissionError:
        return f"错误：没有权限访问目录 '{directory}'。"
    except Exception as e:
        return f"列出目录时发生错误：{e}"
