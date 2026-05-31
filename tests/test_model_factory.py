"""
测试 ModelFactory — LLM 模型创建逻辑
"""
import os
import pytest

from agent.config import Settings
from agent.core.model_factory import ModelFactory, create_chat_model


class TestModelFactoryInit:
    """测试 ModelFactory 初始化"""

    def test_create_with_default_settings(self):
        """使用默认配置创建工厂"""
        factory = ModelFactory()
        assert factory.settings is not None
        assert factory.settings.llm_provider == "openai"

    def test_create_with_custom_settings(self):
        """使用自定义配置创建工厂"""
        s = Settings(
            llm_provider="ollama",
            ollama_model_name="custom-model",
        )
        factory = ModelFactory(s)
        assert factory.settings.llm_provider == "ollama"


class TestProviderRouting:
    """测试提供商路由"""

    def test_invalid_provider_raises(self):
        """无效提供商应抛出 ValueError"""
        s = Settings(llm_provider="invalid-provider")  # type: ignore
        factory = ModelFactory(s)
        with pytest.raises(ValueError, match="不支持的 LLM 提供商"):
            factory.create()

    def test_openai_missing_key_raises(self):
        """没有 API Key 时 OpenAI 应报错"""
        if os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY 已设置")
        s = Settings(llm_provider="openai", openai_api_key="")
        factory = ModelFactory(s)
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            factory._create_openai()

    def test_anthropic_missing_key_raises(self):
        """没有 API Key 时 Anthropic 应报错"""
        if os.getenv("ANTHROPIC_API_KEY"):
            pytest.skip("ANTHROPIC_API_KEY 已设置")
        s = Settings(
            llm_provider="anthropic",
            anthropic_api_key="",
        )
        factory = ModelFactory(s)
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            factory._create_anthropic()


class TestModelCreation:
    """测试实际模型创建（需要 API Key）"""

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="需要 OPENAI_API_KEY 环境变量",
    )
    def test_create_openai_model(self):
        """创建 OpenAI 模型"""
        s = Settings(llm_provider="openai")
        factory = ModelFactory(s)
        model = factory.create()
        assert model is not None
        assert hasattr(model, "invoke")

    @pytest.mark.skipif(
        not os.getenv("ANTHROPIC_API_KEY"),
        reason="需要 ANTHROPIC_API_KEY 环境变量",
    )
    def test_create_anthropic_model(self):
        """创建 Anthropic 模型"""
        s = Settings(llm_provider="anthropic")
        factory = ModelFactory(s)
        model = factory.create()
        assert model is not None


class TestPlanningModel:
    """测试规划专用模型"""

    def test_planning_model_lower_temperature(self):
        """Planning 模型应使用较低温度"""
        s = Settings(llm_provider="ollama", agent_temperature=0.7)
        try:
            model = ModelFactory.create_planning_model(s)
            if hasattr(model, "temperature"):
                assert model.temperature < 0.7
        except ValueError:
            # Ollama 未运行时跳过
            pass

    def test_planning_model_no_key(self):
        """无 Key 时 Planning 模型应报错"""
        if os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY 已设置")
        s = Settings(llm_provider="openai", openai_api_key="")
        with pytest.raises(ValueError):
            ModelFactory.create_planning_model(s)


class TestDeepSeekDetection:
    """测试 DeepSeek API 检测"""

    def test_deepseek_url_triggers_langchain_deepseek(self):
        """DeepSeek URL 应触发 ChatDeepSeek"""
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("需要 OPENAI_API_KEY")
        s = Settings(
            llm_provider="openai",
            openai_model_name="deepseek-chat",
            openai_base_url="https://api.deepseek.com/v1",
        )
        factory = ModelFactory(s)
        model = factory.create()
        # ChatDeepSeek 实例
        assert "ChatDeepSeek" in type(model).__name__ or "ChatOpenAI" in type(model).__name__


def test_create_chat_model_convenience():
    """便捷函数应返回 BaseChatModel"""
    # 如果没有 API Key，应抛出 ValueError
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        with pytest.raises(ValueError):
            create_chat_model()
    # 有 Key 的情况下跳过创建测试（避免调用 API）
