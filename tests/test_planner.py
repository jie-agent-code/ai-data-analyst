"""
测试 TaskPlanner / PlanStep / Plan — 任务规划与数据结构
"""
import json
import pytest

from agent.core.planner import Plan, PlanStep, TaskPlanner


class TestPlanStep:
    """测试单个计划步骤"""

    def test_create_step(self):
        step = PlanStep(
            step=1,
            description="搜索最新新闻",
            tool="web_search",
            expected_output="新闻列表",
        )
        assert step.step == 1
        assert step.description == "搜索最新新闻"
        assert step.tool == "web_search"
        assert step.status == "pending"

    def test_mark_running(self):
        step = PlanStep(step=1, description="测试")
        step.mark_running()
        assert step.status == "running"

    def test_mark_completed(self):
        step = PlanStep(step=1, description="测试")
        step.mark_completed("完成结果")
        assert step.status == "completed"
        assert step.result == "完成结果"

    def test_mark_failed(self):
        step = PlanStep(step=1, description="测试")
        step.mark_failed("错误信息")
        assert step.status == "failed"
        assert step.error == "错误信息"

    def test_to_dict(self):
        step = PlanStep(step=2, description="写文件", tool="write_file")
        d = step.to_dict()
        assert d["step"] == 2
        assert d["description"] == "写文件"
        assert d["tool"] == "write_file"
        assert d["status"] == "pending"

    def test_repr(self):
        step = PlanStep(step=1, description="测试任务")
        r = repr(step)
        assert "Step 1" in r
        assert "测试任务" in r
        # pending 状态
        assert "\u23f3" in r


class TestPlan:
    """测试计划结构"""

    def test_create_plan(self):
        steps = [
            PlanStep(step=1, description="第一步"),
            PlanStep(step=2, description="第二步"),
        ]
        plan = Plan(steps=steps, reasoning="测试思路")
        assert len(plan.steps) == 2
        assert plan.reasoning == "测试思路"
        assert plan.estimated_steps == 2

    def test_pending_steps(self):
        steps = [
            PlanStep(step=1, description="完成"),
            PlanStep(step=2, description="待处理"),
        ]
        steps[0].mark_completed()
        plan = Plan(steps=steps)
        assert len(plan.pending_steps) == 1
        assert plan.pending_steps[0].step == 2

    def test_is_complete(self):
        steps = [PlanStep(step=1, description="任务")]
        plan = Plan(steps=steps)
        assert not plan.is_complete
        steps[0].mark_completed()
        assert plan.is_complete

    def test_is_complete_with_failed(self):
        """失败的步骤也算完成"""
        steps = [PlanStep(step=1, description="失败的任务")]
        plan = Plan(steps=steps)
        steps[0].mark_failed("错误")
        assert plan.is_complete

    def test_has_failures(self):
        steps = [PlanStep(step=1, description="失败")]
        plan = Plan(steps=steps)
        assert not plan.has_failures
        steps[0].mark_failed("错误")
        assert plan.has_failures

    def test_advance(self):
        steps = [
            PlanStep(step=1, description="第一步"),
            PlanStep(step=2, description="第二步"),
        ]
        plan = Plan(steps=steps)
        next_step = plan.advance()
        assert next_step is not None
        assert next_step.status == "running"
        assert next_step.step == 1

    def test_advance_all_complete(self):
        steps = [PlanStep(step=1, description="已完成")]
        steps[0].mark_completed()
        plan = Plan(steps=steps)
        assert plan.advance() is None

    def test_execution_context(self):
        steps = [
            PlanStep(step=1, description="已完成步骤"),
            PlanStep(step=2, description="待处理"),
        ]
        steps[0].mark_completed("结果123")
        plan = Plan(steps=steps)
        ctx = plan.get_execution_context()
        assert "已完成步骤" in ctx
        assert "结果123" in ctx

    def test_format_display(self):
        steps = [PlanStep(step=1, description="测试任务")]
        plan = Plan(steps=steps, reasoning="测试思路")
        display = plan.format_display()
        assert "测试任务" in display
        assert "测试思路" in display

    def test_to_dict(self):
        steps = [
            PlanStep(step=1, description="任务1", tool="web_search"),
            PlanStep(step=2, description="任务2", tool="none"),
        ]
        plan = Plan(steps=steps, reasoning="思路", estimated_steps=2)
        d = plan.to_dict()
        assert len(d["steps"]) == 2
        assert d["reasoning"] == "思路"
        assert d["estimated_steps"] == 2

    def test_current_step(self):
        steps = [PlanStep(step=1, description="当前")]
        plan = Plan(steps=steps)
        assert plan.current_step is None  # 未推进
        plan.advance()
        assert plan.current_step is not None
        assert plan.current_step.status == "running"


class TestTaskPlannerParsing:
    """测试 JSON 解析（不需要 LLM）"""

    def test_parse_valid_json(self):
        """解析标准 JSON 计划"""
        planner = TaskPlanner(llm=None)  # type: ignore - 只测解析
        data = planner._parse_plan_json('''
        ```json
        {
            "plan": [
                {"step": 1, "description": "搜索", "tool": "web_search", "expected_output": "结果"}
            ],
            "estimated_steps": 1,
            "reasoning": "测试"
        }
        ```
        ''')
        assert len(data["plan"]) == 1
        assert data["plan"][0]["description"] == "搜索"

    def test_parse_json_without_code_block(self):
        """解析不带代码块的 JSON"""
        planner = TaskPlanner(llm=None)  # type: ignore
        data = planner._parse_plan_json('''
        {"plan": [{"step": 1, "description": "任务", "tool": "none", "expected_output": "完成"}], "estimated_steps": 1, "reasoning": "简"}
        ''')
        assert len(data["plan"]) == 1

    def test_parse_invalid_json_raises(self):
        """无效 JSON 应抛出 ValueError"""
        planner = TaskPlanner(llm=None)  # type: ignore
        with pytest.raises(ValueError, match="无法解析"):
            planner._parse_plan_json("这不是 JSON")

    def test_parse_trailing_comma(self):
        """尾随逗号的 JSON 应被修复"""
        planner = TaskPlanner(llm=None)  # type: ignore
        data = planner._parse_plan_json('''
        {
            "plan": [{"step": 1, "description": "ok", "tool": "none", "expected_output": "ok"}],
            "estimated_steps": 1,
            "reasoning": "test",
        }
        ''')
        assert len(data["plan"]) == 1

    def test_no_plan_field_raises(self):
        """缺少 plan 字段应报错"""
        planner = TaskPlanner(llm=None)  # type: ignore
        with pytest.raises(ValueError, match="缺少 'plan'"):
            planner._validate_plan_data({"not_plan": [], "estimated_steps": 1, "reasoning": ""})

    def test_empty_plan_raises(self):
        """空 plan 数组应报错"""
        planner = TaskPlanner(llm=None)  # type: ignore
        with pytest.raises(ValueError, match="不能为空"):
            planner._validate_plan_data({"plan": [], "estimated_steps": 0, "reasoning": ""})

    def test_build_plan(self):
        """从字典构建 Plan 对象"""
        planner = TaskPlanner(llm=None)  # type: ignore
        data = {
            "plan": [
                {"step": 1, "description": "任务", "tool": "web_search", "expected_output": "输出"}
            ],
            "estimated_steps": 1,
            "reasoning": "测试思路",
        }
        plan = planner._build_plan(data)
        assert len(plan.steps) == 1
        assert plan.steps[0].tool == "web_search"
        assert plan.reasoning == "测试思路"


class TestTaskPlannerAsync:
    """测试规划器异步方法（需要 LLM）"""

    @pytest.mark.asyncio
    async def test_create_plan_default(self):
        """默认创建计划（简单任务应返回单步计划）"""
        # 传入 None LLM 会立即失败并返回兜底计划
        planner = TaskPlanner(llm=None)  # type: ignore
        plan = await planner.create_plan("简单任务")
        assert len(plan.steps) == 1
        assert plan.steps[0].description == "简单任务"
        # 因 LLM 为 None，应触发异常并返回兜底
        assert "规划失败" in plan.reasoning
