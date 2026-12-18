@echo off
rem camtest: which way opens the camera with a picture (python camtest.py 1: the camera 1)
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv || goto :err
  .venv\Scripts\python -m pip install -r requirements.txt || goto :err
)
.venv\Scripts\python camtest.py %*
goto :eof
:err
echo Kati den pige kala (Python 3 apo python.org?)
pause
