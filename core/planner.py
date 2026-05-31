"""
任务规划器

负责将用户的复杂任务拆解为结构化的子任务计划。
使用低温度 LLM 生成 JSON 格式的步骤列表，
支持计划修正和动态调整。
"""

import json
import logging
import re
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts.planner_prompts import (
    PLANNER_SYSTEM_PROMPT,
    PLANNER_USER_TEMPLATE,
    PLAN_SCHEMA,
)

logger = logging.getLogger(__name__)


class PlanStep:
    """单个计划步骤"""

    def __init__(
        self,
        step: int,
        description: str,
        tool: str = "none",
        expected_output: str = "",
    ):
        self.step = step
        self.description = description
        self.tool = tool
        self.expected_output = expected_output
        self.status: str = "pending"  # pending | running | completed | failed
        self.result: str = ""  # 执行结果
        self.error: str = ""  # 错误信息

    def mark_running(self) -> None:
        self.status = "running"

    def mark_completed(self, result: str = "") -> None:
        self.status = "completed"
        self.result = result

    def mark_failed(self, error: str = "") -> None:
        self.status = "failed"
        self.error = error

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "description": self.description,
            "tool": self.tool,
            "expected_output": self.expected_output,
            "status": self.status,
            "result": self.result,
            "error": self.error,
        }

    def __repr__(self) -> str:
        status_icon = {
            "pending": "⏳",
            "running": "🔄",
            "completed": "✅",
            "failed": "❌",
        }.get(self.status, "⬜")
        return f"  {status_icon} Step {self.step}: {self.description}"


class Plan:
    """任务计划"""

    def __init__(
        self,
        steps: list[PlanStep],
        estimated_steps: int = 0,
        reasoning: str = "",
    ):
        self.steps = steps
        self.estimated_steps = estimated_steps or len(steps)
        self.reasoning = reasoning
        self.current_step_index: int = 0

    @property
    def current_step(self) -> Optional[PlanStep]:
        """当前正在执行的步骤"""
        if 0 <= self.current_step_index < len(self.steps):
            return self.steps[self.current_step_index]
        return None

    @property
    def pending_steps(self) -> list[PlanStep]:
        """尚未执行的步骤"""
        return [s for s in self.steps if s.status == "pending"]

    @property
    def is_complete(self) -> bool:
        """所有步骤是否已完成"""
        return all(s.status in ("completed", "failed", "skipped") for s in self.steps)

    @property
    def has_failures(self) -> bool:
        """是否有失败的步骤"""
        return any(s.status == "failed" for s in self.steps)

    def advance(self) -> Optional[PlanStep]:
        """
        推进到下一个待执行步骤，标记为 running 并返回。

        Returns:
            下一个步骤，如果全部完成则返回 None
        """
        # 找第一个 pending 步骤
        for i, step in enumerate(self.steps):
            if step.status == "pending":
                self.current_step_index = i
                step.mark_running()
                return step
        return None

    def get_execution_context(self) -> str:
        """
        获取执行上下文（已完成步骤的结果汇总）

        Returns:
            格式化的已完成步骤信息
        """
        completed = [s for s in self.steps if s.status == "completed"]
        failed = [s for s in self.steps if s.status == "failed"]

        lines = []

        if completed:
            lines.append("已完成步骤的结果：")
            for s in completed:
                lines.append(f"  Step {s.step} ({s.description}): {s.result[:500]}")

        if failed:
            lines.append("失败的步骤：")
            for s in failed:
                lines.append(f"  Step {s.step} ({s.description}): {s.error[:300]}")

        return "\n".join(lines) if lines else ""

    def to_dict(self) -> dict:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "estimated_steps": self.estimated_steps,
            "reasoning": self.reasoning,
            "current_step_index": self.current_step_index,
        }

    def format_display(self) -> str:
        """格式化显示计划"""
        lines = [
            f"📋 任务计划（共 {len(self.steps)} 步）",
            f"   思路：{self.reasoning}",
            "",
        ]
        for s in self.steps:
            lines.append(str(s))
        return "\n".join(lines)


class TaskPlanner:
    """任务规划器

    使用 LLM 将复杂任务拆解为结构化的子任务计划。
    """

    def __init__(self, llm: BaseChatModel):
        """
        Args:
            llm: 规划专用 LLM（低温度，确保稳定输出）
        """
        self.llm = llm

    async def create_plan(
        self,
        task: str,
        context: str = "",
    ) -> Plan:
        """
        根据任务描述创建执行计划。

        Args:
            task: 用户任务描述
            context: 额外上下文（如历史摘要、环境信息）

        Returns:
            Plan 对象
        """
        # 构建 prompt
        system_prompt = PLANNER_SYSTEM_PROMPT
        user_prompt = PLANNER_USER_TEMPLATE.format(
            task=task,
            context=context if context else "（无额外上下文）",
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # 调用 LLM（非流式，需要完整 JSON）
        try:
            response = await self.llm.ainvoke(messages)
            plan_data = self._parse_plan_json(str(response.content))
            plan = self._build_plan(plan_data)
            logger.info(
                "规划完成: %d 步, 思路: %s",
                len(plan.steps),
                plan.reasoning[:80],
            )
            return plan

        except Exception as e:
            logger.error("规划失败: %s", e)
            # 返回单步骤兜底计划
            return Plan(
                steps=[PlanStep(step=1, description=task, tool="none")],
                reasoning=f"规划失败，直接执行: {e}",
            )

    async def revise_plan(
        self,
        plan: Plan,
        execution_status: str,
    ) -> Plan:
        """
        修正计划（执行遇到问题时调用）。

        将已完成步骤保留，重新规划剩余步骤。

        Args:
            plan: 原始计划
            execution_status: 执行状态描述（包含已完成和失败信息）

        Returns:
            修正后的新 Plan
        """
        # 保留已完成的步骤
        completed_steps = [
            s.to_dict() for s in plan.steps if s.status == "completed"
        ]

        # 重新规划剩余任务
        remaining_description = ";\n".join(
            s.description for s in plan.steps if s.status in ("pending", "failed")
        )

        system_prompt = f"""{PLANNER_SYSTEM_PROMPT}

当前计划中部分步骤执行失败，请根据以下信息调整后续步骤：
{execution_status}

请重新规划尚未完成的步骤。"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"请为以下剩余任务制定新计划：\n{remaining_description}"),
        ]

        try:
            response = await self.llm.ainvoke(messages)
            new_plan_data = self._parse_plan_json(str(response.content))

            # 合并：已完成 + 新计划
            new_steps = self._build_plan(new_plan_data).steps
            # 重编号
            all_steps = completed_steps
            for s in new_steps:
                all_steps.append(s.to_dict())

            combined_data = {
                "plan": [],
                "estimated_steps": len(all_steps),
                "reasoning": f"计划已修正: {execution_status[:100]}",
            }

            # 重建步骤
            for i, sd in enumerate(all_steps):
                combined_data["plan"].append({
                    "step": i + 1,
                    "description": sd.get("description", ""),
                    "tool": sd.get("tool", "none"),
                    "expected_output": sd.get("expected_output", ""),
                })

            return self._build_plan(combined_data)

        except Exception as e:
            logger.error("计划修正失败: %s", e)
            return plan

    # ======================== 内部方法 ========================

    def _parse_plan_json(self, raw_text: str) -> dict:
        """从 LLM 输出中解析 JSON 计划"""
        # 尝试提取 JSON 块
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text)
        if json_match:
            raw_text = json_match.group(1)

        # 尝试查找 JSON 对象
        json_match = re.search(r"\{[\s\S]*\}", raw_text)
        if json_match:
            raw_text = json_match.group(0)

        try:
            data = json.loads(raw_text)
            self._validate_plan_data(data)
            return data
        except json.JSONDecodeError:
            # 尝试修复常见 JSON 问题
            cleaned = raw_text.strip()
            cleaned = re.sub(r",\s*}", "}", cleaned)
            cleaned = re.sub(r",\s*]", "]", cleaned)
            try:
                data = json.loads(cleaned)
                self._validate_plan_data(data)
                return data
            except json.JSONDecodeError:
                raise ValueError(f"无法解析 LLM 输出的 JSON: {raw_text[:300]}")

    @staticmethod
    def _validate_plan_data(data: dict) -> None:
        """验证计划数据基本结构"""
        if "plan" not in data:
            raise ValueError("计划数据缺少 'plan' 字段")
        if not isinstance(data["plan"], list):
            raise ValueError("'plan' 必须是数组")
        if not data["plan"]:
            raise ValueError("'plan' 不能为空")

    @staticmethod
    def _build_plan(data: dict) -> Plan:
        """从字典构建 Plan 对象"""
        steps = []
        for item in data["plan"]:
            steps.append(PlanStep(
                step=item.get("step", len(steps) + 1),
                description=item.get("description", ""),
                tool=item.get("tool", "none"),
                expected_output=item.get("expected_output", ""),
            ))
        return Plan(
            steps=steps,
            estimated_steps=data.get("estimated_steps", len(steps)),
            reasoning=data.get("reasoning", ""),
        )
