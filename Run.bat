@echo off
rem Double-click to analyse a video, a folder or a study. Finds (or offers to install) uv, then runs Run.py.
setlocal
rem uv cannot hardlink between drives (cache and project) and would say so on every start: copy instead.
set "UV_LINK_MODE=copy"
cd /d "%~dp0"

where uv >nul 2>nul
if %errorlevel%==0 goto run_uv

if exist "%USERPROFILE%\.local\bin\uv.exe" (
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
  goto run_uv
)

rem Always uv: it installs the package versions fixed in uv.lock, the ones the results were validated with.
rem An installed Python is not used, because its numpy/scipy/pandas may differ.

echo uv (a small tool that installs Python and this program's packages) was not found.
choice /M "Install uv now with its official installer from astral.sh"
if errorlevel 2 goto end
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

:run_uv
uv run --frozen --project . python Run.py

:end
echo.
pause
