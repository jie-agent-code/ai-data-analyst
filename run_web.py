"""Chainlit Web UI 启动脚本"""
import os
import sys

# 设置 PYTHONPATH，确保 agent 模块可导入
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print(f"PYTHONPATH: {project_root}")
print("Starting AI Agent Web UI...")
print("Open http://localhost:8000 in your browser")
print("-" * 50)

# 启动 Chainlit
from chainlit.cli import run_chainlit
from chainlit.config import load_module

# 加载 app 模块
target_path = os.path.join(os.path.dirname(__file__), "ui", "app.py")
run_chainlit(target_path)
