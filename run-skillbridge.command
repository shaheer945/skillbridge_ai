#!/bin/bash
# Double-click this file on Mac to run SkillBridge AI.
cd "$(dirname "$0")" || exit 1
if [ ! -d ".venv" ]; then
  echo "First run: setting up (one time, 2-3 minutes)..."
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
echo "SkillBridge AI starting... browser will open."
.venv/bin/streamlit run app.py
