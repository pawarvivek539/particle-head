@echo off
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
if exist "%HERE%.venv\.ready" goto run
echo First run: setting up (a few minutes, only once)...
where uv >nul 2>nul
if %errorlevel%==0 (
  uv venv -q --clear --python 3.12 "%HERE%.venv" || goto fail
  uv pip install -q --python "%PY%" -r "%HERE%requirements.txt" || goto fail
) else (
  py -3 -c "import sys; sys.exit(not (3,12) <= sys.version_info[:2] <= (3,14))" 2>nul || goto nopython
  py -3 -m venv --clear "%HERE%.venv" || goto fail
  "%PY%" -m pip install -q --disable-pip-version-check -r "%HERE%requirements.txt" || goto fail
)
type nul > "%HERE%.venv\.ready"
:run
if "%~1"=="" (
  echo Usage: run.bat my_video.mp4     add --preview for a quick look, --help for options
  exit /b 1
)
set "PYTHONPATH=%HERE%"
set "PYTHONUTF8=1"
"%PY%" -m particle_head %*
exit /b %errorlevel%
:nopython
echo Python 3.12 or newer is needed. Get it from https://www.python.org/downloads/ and run this again.
exit /b 1
:fail
echo Setup failed. Check your internet connection and run this again.
exit /b 1
