"""
测试工具层 — 安全校验、路径防护、代码沙箱
"""
import os
import tempfile
from pathlib import Path

import pytest

from agent.config import Settings
from agent.tools.file_tools import _safe_resolve
from agent.tools.code_tools import _validate_code, _FORBIDDEN_IMPORTS


class TestSafeResolve:
    """测试路径安全检查"""

    def test_resolve_within_workspace(self, monkeypatch):
        """工作目录内的路径应正常解析"""
        tmp = tempfile.mkdtemp()
        monkeypatch.setattr(
            "agent.tools.file_tools.get_settings",
            lambda: Settings(tool_file_workspace=tmp),
        )
        resolved = _safe_resolve("test.txt")
        assert tmp in str(resolved)
        assert resolved.name == "test.txt"

    def test_resolve_parent_traversal_blocked(self, monkeypatch):
        """路径穿越攻击应被拦截"""
        tmp = tempfile.mkdtemp()
        monkeypatch.setattr(
            "agent.tools.file_tools.get_settings",
            lambda: Settings(tool_file_workspace=tmp),
        )
        with pytest.raises(ValueError, match="超出了工作目录"):
            _safe_resolve("../../etc/passwd")

    def test_resolve_absolute_path_traversal(self, monkeypatch):
        """绝对路径越界应被拦截"""
        tmp = tempfile.mkdtemp()
        monkeypatch.setattr(
            "agent.tools.file_tools.get_settings",
            lambda: Settings(tool_file_workspace=tmp),
        )
        with pytest.raises(ValueError, match="超出了工作目录"):
            _safe_resolve("/etc/passwd")

    def test_resolve_subdir_ok(self, monkeypatch):
        """工作目录下的子目录应正常"""
        tmp = tempfile.mkdtemp()
        monkeypatch.setattr(
            "agent.tools.file_tools.get_settings",
            lambda: Settings(tool_file_workspace=tmp),
        )
        resolved = _safe_resolve("subdir/nested/file.py")
        assert tmp in str(resolved)
        assert resolved.name == "file.py"


class TestReadFile:
    """测试 read_file 工具"""

    def test_read_nonexistent_file(self):
        """读取不存在的文件应返回错误"""
        from agent.tools.file_tools import read_file
        result = read_file.invoke({"file_path": "nonexistent_xyz.txt"})
        assert "不存在" in result or "错误" in result

    def test_read_and_write(self, monkeypatch):
        """写入后读取应返回内容"""
        tmp = tempfile.mkdtemp()
        monkeypatch.setattr(
            "agent.tools.file_tools.get_settings",
            lambda: Settings(tool_file_workspace=tmp),
        )
        from agent.tools.file_tools import read_file, write_file

        content = "Hello, 测试内容!"
        write_result = write_file.invoke({"file_path": "test_rw.txt", "content": content})
        assert "成功" in write_result

        read_result = read_file.invoke({"file_path": "test_rw.txt"})
        assert content in read_result

    def test_read_large_file(self, monkeypatch):
        """超 10MB 文件应被拒绝"""
        tmp = tempfile.mkdtemp()
        monkeypatch.setattr(
            "agent.tools.file_tools.get_settings",
            lambda: Settings(tool_file_workspace=tmp),
        )
        from agent.tools.file_tools import read_file

        # 创建一个标记为大的文件（不实际写 10MB）
        large_path = Path(tmp) / "large.bin"
        with open(large_path, "wb") as f:
            f.seek(11 * 1024 * 1024 - 1)  # 11 MB
            f.write(b"\0")

        result = read_file.invoke({"file_path": "large.bin"})
        assert "超过了" in result or "MB" in result


class TestListDirectory:
    """测试 list_directory 工具"""

    def test_list_empty_dir(self, monkeypatch):
        """列出空目录"""
        tmp = tempfile.mkdtemp()
        monkeypatch.setattr(
            "agent.tools.file_tools.get_settings",
            lambda: Settings(tool_file_workspace=tmp),
        )
        from agent.tools.file_tools import list_directory
        result = list_directory.invoke({"directory": "."})
        assert "空" in result

    def test_list_with_files(self, monkeypatch):
        """列出包含文件的目录"""
        tmp = tempfile.mkdtemp()
        monkeypatch.setattr(
            "agent.tools.file_tools.get_settings",
            lambda: Settings(tool_file_workspace=tmp),
        )
        # 创建一些文件
        (Path(tmp) / "a.txt").write_text("a")
        (Path(tmp) / "b.py").write_text("b")
        (Path(tmp) / "subdir").mkdir()

        from agent.tools.file_tools import list_directory
        result = list_directory.invoke({"directory": "."})
        assert "a.txt" in result
        assert "b.py" in result
        assert "subdir" in result


class TestCodeValidation:
    """测试代码沙箱安全验证"""

    def test_valid_code_passes(self):
        """合法代码应通过验证"""
        code = "x = 1 + 1\nprint(x)"
        assert _validate_code(code) is None

    def test_import_blocked_via_ast(self):
        """import 语句应被 AST 拦截"""
        code = "import os\nprint(os.getcwd())"
        error = _validate_code(code)
        assert error is not None
        assert "import" in error.lower() or "禁止" in error

    def test_from_import_blocked(self):
        """from...import 应被拦截"""
        code = "from os import system\nsystem('ls')"
        error = _validate_code(code)
        assert error is not None
        assert "import" in error.lower() or "禁止" in error

    def test_dunder_access_blocked(self):
        """__class__ 等特殊属性应被拦截"""
        code = "x = ''.__class__.__mro__"
        error = _validate_code(code)
        assert error is not None

    def test_import_function_blocked(self):
        """__import__ 函数应被拦截"""
        code = "m = __import__('os')\nprint(m.getcwd())"
        error = _validate_code(code)
        assert error is not None
        assert "__import__" in error

    def test_simple_math_passes(self):
        """简单数学代码应通过"""
        code = "result = sum(range(100))\nprint(result)"
        assert _validate_code(code) is None

    def test_syntax_error_caught(self):
        """语法错误应被捕获"""
        code = "def foo("
        error = _validate_code(code)
        assert error is not None
        assert "语法" in error

    def test_all_allowed_builtins(self):
        """安全内置函数应可通过"""
        code = """
result = []
for i in range(10):
    result.append(i * 2)
print(len(result))
print(max(result))
print(sorted(result, reverse=True))
"""
        assert _validate_code(code) is None


class TestExecutePython:
    """测试 execute_python 工具"""

    def test_simple_execution(self):
        """简单执行"""
        from agent.tools.code_tools import execute_python
        result = execute_python.invoke({"code": "print(42)"})
        assert "42" in result

    def test_math_execution(self):
        """数学计算（math 已在沙箱中预导入）"""
        from agent.tools.code_tools import execute_python
        result = execute_python.invoke({"code": "print(math.sqrt(16))"})
        assert "4" in result

    def test_import_blocked_in_execution(self):
        """import os 应在执行时被拦截"""
        from agent.tools.code_tools import execute_python
        result = execute_python.invoke({"code": "import os"})
        assert "错误" in result or "禁止" in result

    def test_no_output(self):
        """无输出代码"""
        from agent.tools.code_tools import execute_python
        result = execute_python.invoke({"code": "x = 100"})
        assert "无输出" in result or "完成" in result

    def test_empty_code(self):
        """空代码字符串应返回友好提示"""
        from agent.tools.code_tools import execute_python
        result = execute_python.invoke({"code": ""})
        # 空代码在 compile 时可能报 SyntaxError，execute_python 会捕获并返回错误
        assert "错误" in result or "无输出" in result or "完成" in result

    def test_eval_blocked_in_execution(self):
        """eval() 不在安全白名单，执行时应报错"""
        from agent.tools.code_tools import execute_python
        result = execute_python.invoke({"code": 'eval("1+1")'})
        assert "错误" in result or "NameError" in result

    def test_exec_blocked_in_execution(self):
        """exec() 不在安全白名单，执行时应报错"""
        from agent.tools.code_tools import execute_python
        result = execute_python.invoke({"code": 'exec("x=1")'})
        assert "错误" in result or "NameError" in result

    def test_dunder_subclass_chain_blocked(self):
        """().__class__.__bases__[0].__subclasses__() 子类链应被 AST 拦截"""
        from agent.tools.code_tools import _validate_code
        code = "().__class__.__bases__[0].__subclasses__()"
        error = _validate_code(code)
        # AST 检测到 __class__.__bases__ 开头的特殊属性访问
        assert error is not None
        assert "禁止" in error
