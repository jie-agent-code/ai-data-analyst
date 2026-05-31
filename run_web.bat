@echo off
set PYTHONPATH=e:\codebuddy\xiangmu
echo Starting AI Agent Web UI...
echo Open http://localhost:8000 in your browser
python -m chainlit run ui/app.py --port 8000
pause
