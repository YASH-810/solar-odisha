@echo off
cd /d "%~dp0"
if not exist .venv\installed.txt (
  python -m venv .venv && .venv\Scripts\python -m pip install -r requirements.txt && echo ok> .venv\installed.txt || goto :fail
)
if not exist model.joblib (
  if exist data\private\statement_5\train (
    .venv\Scripts\python train.py data\private\statement_5 || goto :fail
  ) else (
    .venv\Scripts\python make_sample.py && .venv\Scripts\python train.py data\sample || goto :fail
  )
)
echo Open http://127.0.0.1:8000   Solar desk: http://127.0.0.1:8000/desk
.venv\Scripts\python -m uvicorn app:app --port 8000
goto :eof
:fail
echo Setup failed. See the message above.
pause
