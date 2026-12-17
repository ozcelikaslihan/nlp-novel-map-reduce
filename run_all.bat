@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
if not exist results mkdir results

set PY=python
python --version >nul 2>&1 || set PY=py
%PY% --version >nul 2>&1 || (echo Python was not found. Install it from python.org & pause & exit /b 1)
where ollama >nul 2>&1 || (echo Ollama was not found. Install it from ollama.com & pause & exit /b 1)

echo [1/5] Python packages
if not exist .venv %PY% -m venv .venv
.venv\Scripts\python.exe -m pip install -q -r requirements.txt || (echo Package installation failed & pause & exit /b 1)

echo [2/5] Models (about 4.2 GB, only the first time)
ollama pull gemma3:4b-it-q4_K_M || (echo Model download failed & pause & exit /b 1)
ollama pull gemma3:1b-it-q4_K_M || (echo Model download failed & pause & exit /b 1)

echo [3/5] Text of the novel and reference summary
.venv\Scripts\python.exe prepare_data.py || (echo Data preparation failed & pause & exit /b 1)

echo [4/5] System information
(ollama --version & .venv\Scripts\python.exe --version & nvidia-smi & wmic cpu get name & wmic computersystem get totalphysicalmemory) > results\system.txt 2>&1

echo [5/5] Experiments. If you close this window, the next start continues where it stopped.
.venv\Scripts\python.exe run_experiments.py
echo.
echo Done. The results are in the results folder.
pause
