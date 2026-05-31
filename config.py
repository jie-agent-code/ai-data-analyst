"""
全局配置管理

使用 pydantic-settings 从 .env 文件和环境变量加载配置。
所有 LLM 提供商、Agent 行为参数、工具参数统一管理。
"""

import os
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置，自动从 .env 和环境变量加载"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ==================== LLM 提供商 ====================
    llm_provider: Literal["openai", "anthropic", "ollama", "deepseek", "siliconflow"] = Field(
        default="openai",
        description="当前使用的 LLM 提供商",
    )

    # ==================== OpenAI 配置 ====================
    openai_api_key: str = Field(
        default="",
        description="OpenAI API Key",
    )
    openai_model_name: str = Field(
        default="gpt-4o",
        description="OpenAI 模型名称",
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI API 基础 URL（可替换为代理地址）",
    )

    # ==================== DeepSeek 配置 ====================
    deepseek_api_key: str = Field(
        default="",
        description="DeepSeek API Key（留空则回退到 OPENAI_API_KEY）",
    )
    deepseek_model_name: str = Field(
        default="deepseek-chat",
        description="DeepSeek 模型名称",
    )
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        description="DeepSeek API 基础 URL",
    )

    # ==================== SiliconFlow 配置 ====================
    siliconflow_api_key: str = Field(
        default="",
        description="SiliconFlow API Key（留空则回退到 OPENAI_API_KEY）",
    )
    siliconflow_model_name: str = Field(
        default="deepseek-ai/DeepSeek-V3",
        description="SiliconFlow 模型名称",
    )
    siliconflow_base_url: str = Field(
        default="https://api.siliconflow.cn/v1",
        description="SiliconFlow API 基础 URL",
    )

    # ==================== Anthropic 配置 ====================
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API Key",
    )
    anthropic_model_name: str = Field(
        default="claude-sonnet-4-20250514",
        description="Anthropic 模型名称",
    )

    # ==================== Ollama 配置 ====================
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama 服务地址",
    )
    ollama_model_name: str = Field(
        default="llama3.1",
        description="Ollama 模型名称",
    )

    # ==================== Agent 行为配置 ====================
    agent_max_iterations: int = Field(
        default=15,
        ge=1,
        le=100,
        description="Agent 最大推理迭代次数",
    )
    agent_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="LLM 温度参数",
    )
    agent_verbose: bool = Field(
        default=True,
        description="是否输出详细日志",
    )

    # ==================== 记忆配置 ====================
    memory_max_tokens: int = Field(
        default=8000,
        ge=1000,
        description="短期记忆窗口最大 token 数",
    )
    memory_summary_threshold: int = Field(
        default=6000,
        ge=500,
        description="触发摘要生成的 token 阈值",
    )
    session_dir: str = Field(
        default="./sessions",
        description="会话持久化目录",
    )

    # ==================== 工具配置 ====================
    tool_file_workspace: str = Field(
        default="./workspace",
        description="文件工具的安全工作目录",
    )
    tool_code_timeout: int = Field(
        default=30,
        ge=1,
        le=120,
        description="代码执行超时时间（秒）",
    )
    tool_search_max_results: int = Field(
        default=10,
        ge=1,
        le=20,
        description="搜索工具最大返回结果数",
    )
    tool_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="工具调用失败最大重试次数",
    )
    tool_retry_base_delay: float = Field(
        default=1.0,
        ge=0.1,
        le=60.0,
        description="工具重试基础延迟（秒），每次翻倍",
    )
    tool_retry_max_delay: float = Field(
        default=30.0,
        ge=1.0,
        le=120.0,
        description="工具重试最大延迟上限（秒）",
    )

    # ==================== 仪表盘配置 ====================
    dashboard_port: int = Field(
        default=8501,
        ge=1024,
        le=65535,
        description="Streamlit 仪表盘端口",
    )
    dashboard_upload_dir: str = Field(
        default="./uploads",
        description="用户上传文件暂存目录",
    )

    # ==================== 报告配置 ====================
    report_output_dir: str = Field(
        default="./reports",
        description="自动生成报告的输出目录",
    )
    report_company_name: str = Field(
        default="AI Agent",
        description="报告封面公司/项目名称",
    )

    @field_validator("session_dir", "tool_file_workspace", "dashboard_upload_dir", "report_output_dir", mode="after")
    @classmethod
    def ensure_absolute_path(cls, v: str) -> str:
        """确保路径为绝对路径"""
        if not os.path.isabs(v):
            v = os.path.abspath(v)
        return v

    @field_validator("openai_base_url", "deepseek_base_url", "siliconflow_base_url", mode="after")
    @classmethod
    def strip_trailing_slash(cls, v: str) -> str:
        """去除 URL 末尾斜杠"""
        return v.rstrip("/")

    @field_validator("ollama_base_url", mode="after")
    @classmethod
    def strip_trailing_slash_ollama(cls, v: str) -> str:
        """去除 Ollama URL 末尾斜杠"""
        return v.rstrip("/")


# ==================== Matplotlib 中文字体配置 ====================

def _detect_chinese_font() -> str:
    """跨平台检测可用的中文字体，返回字体名称。"""
    import sys

    # 各平台常用中文字体优先级列表
    if sys.platform == "win32":
        candidates = [
            "Microsoft YaHei",
            "SimHei",
            "SimSun",
            "KaiTi",
            "FangSong",
            "YouYuan",
        ]
    elif sys.platform == "darwin":
        candidates = [
            "Arial Unicode MS",
            "PingFang SC",
            "Heiti SC",
            "STHeiti",
            "Apple LiGothic",
        ]
    else:  # Linux
        candidates = [
            "WenQuanYi Micro Hei",
            "WenQuanYi Zen Hei",
            "Noto Sans CJK SC",
            "Noto Sans SC",
            "AR PL UMing CN",
            "DejaVu Sans",
        ]

    try:
        from matplotlib.font_manager import FontManager
        fm = FontManager()
        available = {f.name for f in fm.ttflist}
    except Exception:
        return candidates[0]  # fallback: 返回首选字体名

    for font_name in candidates:
        if font_name in available:
            return font_name

    return candidates[0]


def _setup_matplotlib_font() -> None:
    """全局配置 matplotlib 中文字体，使所有图表中文正常显示。"""
    try:
        import matplotlib
    except ImportError:
        return  # matplotlib 未安装，静默跳过

    font_name = _detect_chinese_font()

    matplotlib.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False  # 解决负号 '-' 显示为方块的问题

    import logging
    logger = logging.getLogger(__name__)
    logger.debug("matplotlib 中文字体已配置: %s", font_name)


# 模块加载时自动配置 matplotlib 中文字体
_setup_matplotlib_font()

# 全局单例
settings = Settings()


def get_settings() -> Settings:
    """获取全局配置实例"""
    return settings
