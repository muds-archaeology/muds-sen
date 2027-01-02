@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set RUN=
if not exist main.py goto zip
if exist python\python.exe goto own
py -3 --version >nul 2>nul && set RUN=py -3
if not defined RUN python --version >nul 2>nul && set RUN=python
if not defined RUN goto nopy
%RUN% main.py %*
if errorlevel 1 pause
popd
exit /b
:own
python\python.exe -X utf8 -B main.py %*
if errorlevel 1 pause
popd
exit /b
:nopy
type jt\python.txt
pause
exit /b 1
:zip
echo ZIP wo tenkai (subete tenkai) shitekara, start.cmd wo hiraite kudasai.
echo Please extract all files from the ZIP first, then open start.cmd.
pause
exit /b 1
