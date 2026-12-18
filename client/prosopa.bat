@echo off
rem prosopa: the camera, with a name above each face (q or Esc: out)
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv || goto :err
  .venv\Scripts\python -m pip install -r requirements.txt || goto :err
)
.venv\Scripts\python prosopa.py %*
goto :eof
:err
echo Kati den pige kala (Python 3 apo python.org?)
pause
