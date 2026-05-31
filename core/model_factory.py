"""
ChatModel 工厂

根据配置动态创建 LangChain ChatModel 实例。
支持 OpenAI、DeepSeek、Anthropic、Ollama，统一接口，上层无感知。
"""

import logging
from typing import Dict

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent.config import Settings, get_settings

logger = logging.getLogger(__name__)


class ModelFactory:
    """LLM 模型工厂，根据配置创建对应的 ChatModel 实例"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def create(self) -> BaseChatModel:
        """根据 llm_provider 配置创建对应的 ChatModel"""
        provider_map: Dict[str, callable] = {
            "openai": self._create_openai,
            "deepseek": self._create_deepseek,
            "siliconflow": self._create_siliconflow,
            "anthropic": self._create_anthropic,
            "ollama": self._create_ollama,
        }

        provider = self.settings.llm_provider
        if provider not in provider_map:
            raise ValueError(
                f"不支持的 LLM 提供商: {provider}，"
                f"可选值: {list(provider_map.keys())}"
            )

        model = provider_map[provider]()
        logger.info("成功创建 %s ChatModel: %s", provider, model.model_name)
        return model

    def _create_openai(self) -> BaseChatModel:
        """创建 OpenAI / DeepSeek ChatModel"""
        api_key = self.settings.openai_api_key
        if not api_key:
            raise ValueError(
                "未配置 OPENAI_API_KEY，请在 .env 文件中设置或设置环境变量"
            )

        base_url = self.settings.openai_base_url or None

        # 检测 DeepSeek API，使用 langchain_deepseek 官方包
        # 禁用 thinking 模式以避免 tool-calling 场景下的 reasoning_content 回传问题
        if base_url and "deepseek" in base_url.lower():
            from langchain_deepseek import ChatDeepSeek

            return ChatDeepSeek(
                model=self.settings.openai_model_name,
                api_key=api_key,
                api_base=base_url,
                temperature=self.settings.agent_temperature,
                streaming=True,
                verbose=self.settings.agent_verbose,
                extra_body={"thinking": {"type": "disabled"}},
            )

        return ChatOpenAI(
            model=self.settings.openai_model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=self.settings.agent_temperature,
            streaming=True,
            verbose=self.settings.agent_verbose,
        )

    def _create_anthropic(self) -> BaseChatModel:
        """创建 Anthropic ChatModel"""
        from langchain_anthropic import ChatAnthropic

        api_key = self.settings.anthropic_api_key
        if not api_key:
            raise ValueError(
                "未配置 ANTHROPIC_API_KEY，请在 .env 文件中设置或设置环境变量"
            )

        return ChatAnthropic(
            model=self.settings.anthropic_model_name,
            api_key=api_key,
            temperature=self.settings.agent_temperature,
            streaming=True,
            verbose=self.settings.agent_verbose,
        )

    def _create_deepseek(self) -> BaseChatModel:
        """创建 DeepSeek ChatModel（使用 langchain_deepseek 官方包）"""
        from langchain_deepseek import ChatDeepSeek

        # 优先使用独立配置，回退到 openai 共享配置
        api_key = self.settings.deepseek_api_key or self.settings.openai_api_key
        if not api_key:
            raise ValueError(
                "未配置 DEEPSEEK_API_KEY 或 OPENAI_API_KEY，请在 .env 文件中设置"
            )

        base_url = self.settings.deepseek_base_url or "https://api.deepseek.com/v1"
        model = self.settings.deepseek_model_name or "deepseek-chat"

        return ChatDeepSeek(
            model=model,
            api_key=api_key,
            api_base=base_url,
            temperature=self.settings.agent_temperature,
            streaming=True,
            verbose=self.settings.agent_verbose,
            extra_body={"thinking": {"type": "disabled"}},
        )

    def _create_siliconflow(self) -> BaseChatModel:
        """创建 SiliconFlow ChatModel（兼容 OpenAI 协议）"""
        # 优先使用独立配置，回退到 openai 共享配置
        api_key = self.settings.siliconflow_api_key or self.settings.openai_api_key
        if not api_key:
            raise ValueError(
                "未配置 SILICONFLOW_API_KEY 或 OPENAI_API_KEY，请在 .env 文件中设置"
            )

        base_url = self.settings.siliconflow_base_url or "https://api.siliconflow.cn/v1"
        model = self.settings.siliconflow_model_name or "deepseek-ai/DeepSeek-V3"

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=self.settings.agent_temperature,
            streaming=True,
            verbose=self.settings.agent_verbose,
        )

    def _create_ollama(self) -> BaseChatModel:
        """创建 Ollama ChatModel（支持本地模型和兼容 API）"""
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=self.settings.ollama_model_name,
            base_url=self.settings.ollama_base_url,
            temperature=self.settings.agent_temperature,
            verbose=self.settings.agent_verbose,
            # Ollama 原生不支持流式 Function Calling，
            # LangChain 会自动处理降级
        )

    @classmethod
    def create_planning_model(cls, settings: Settings | None = None) -> BaseChatModel:
        """
        创建用于任务规划的模型实例（低温度，更确定性的输出）

        Planning 阶段需要精确的结构化 JSON 输出，
        因此使用较低的温度值。
        """
        s = settings or get_settings()
        provider = s.llm_provider

        if provider == "openai":
            api_key = s.openai_api_key
            if not api_key:
                raise ValueError("未配置 OPENAI_API_KEY")

            base_url = s.openai_base_url or None

            if base_url and "deepseek" in base_url.lower():
                from langchain_deepseek import ChatDeepSeek

                return ChatDeepSeek(
                    model=s.openai_model_name,
                    api_key=api_key,
                    api_base=base_url,
                    temperature=0.2,
                    verbose=s.agent_verbose,
                    extra_body={"thinking": {"type": "disabled"}},
                )

            return ChatOpenAI(
                model=s.openai_model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=0.2,
                verbose=s.agent_verbose,
            )

        elif provider == "deepseek":
            from langchain_deepseek import ChatDeepSeek

            api_key = s.deepseek_api_key or s.openai_api_key
            if not api_key:
                raise ValueError("未配置 DEEPSEEK_API_KEY 或 OPENAI_API_KEY")

            base_url = s.deepseek_base_url or "https://api.deepseek.com/v1"
            model = s.deepseek_model_name or "deepseek-chat"

            return ChatDeepSeek(
                model=model,
                api_key=api_key,
                api_base=base_url,
                temperature=0.2,
                verbose=s.agent_verbose,
                extra_body={"thinking": {"type": "disabled"}},
            )

        elif provider == "siliconflow":
            api_key = s.siliconflow_api_key or s.openai_api_key
            if not api_key:
                raise ValueError("未配置 SILICONFLOW_API_KEY 或 OPENAI_API_KEY")

            base_url = s.siliconflow_base_url or "https://api.siliconflow.cn/v1"
            model = s.siliconflow_model_name or "deepseek-ai/DeepSeek-V3"

            return ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=0.2,
                verbose=s.agent_verbose,
            )

        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            api_key = s.anthropic_api_key
            if not api_key:
                raise ValueError("未配置 ANTHROPIC_API_KEY")

            return ChatAnthropic(
                model=s.anthropic_model_name,
                api_key=api_key,
                temperature=0.2,
                verbose=s.agent_verbose,
            )

        elif provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=s.ollama_model_name,
                base_url=s.ollama_base_url,
                temperature=0.2,
                verbose=s.agent_verbose,
            )

        raise ValueError(f"不支持的 LLM 提供商: {provider}")


# 便捷函数
def create_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """快捷创建执行用 ChatModel"""
    return ModelFactory(settings).create()


def create_planning_model(settings: Settings | None = None) -> BaseChatModel:
    """快捷创建规划用 ChatModel（低温度）"""
    return ModelFactory.create_planning_model(settings)
