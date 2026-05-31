"""
测试内容生成工具
"""
import json

from agent.tools.content_tools import research_and_write, batch_process_pdfs


class TestResearchAndWrite:
    """测试 research_and_write 工具"""

    def test_basic_invocation(self):
        """基本调用应返回 pipeline 启动信息"""
        result = research_and_write.invoke({"topic": "Python 3.13 新特性", "sources_count": 2})
        data = json.loads(result)
        assert data["status"] == "started"
        assert data["topic"] == "Python 3.13 新特性"
        assert data["sources_count"] == 2
        assert "pipeline" in data

    def test_default_style(self):
        """默认风格应为 article"""
        result = research_and_write.invoke({"topic": "测试主题"})
        data = json.loads(result)
        assert data["style"] == "article"

    def test_report_style(self):
        """指定研究报告风格"""
        result = research_and_write.invoke({"topic": "AI 发展", "style": "report"})
        data = json.loads(result)
        assert data["style"] == "report"


class TestBatchProcessPdfs:
    """测试 batch_process_pdfs 工具"""

    def test_empty_paths_returns_error(self):
        """空路径应返回错误"""
        result = batch_process_pdfs.invoke({"file_paths": ""})
        data = json.loads(result)
        assert "error" in data

    def test_nonexistent_file(self):
        """不存在的文件应在结果中标记错误"""
        result = batch_process_pdfs.invoke({"file_paths": "nonexistent_file.pdf"})
        data = json.loads(result)
        # Pipeline 正常执行完成，但该文件标记为错误
        assert data.get("status") == "completed"
        # 查看具体文件的处理结果
        summaries = data.get("summaries", [])
        assert len(summaries) > 0
        assert "error" in summaries[0]

    def test_multiple_paths_parsing(self):
        """多个路径应正确解析——三个文件都标记错误"""
        result = batch_process_pdfs.invoke({"file_paths": "a.pdf, b.pdf, c.pdf"})
        data = json.loads(result)
        assert data["file_count"] == 3
        assert data["status"] == "completed"
        assert len(data["summaries"]) == 3
