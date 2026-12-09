@echo off
rem Double-click to write the synthetic examples to examples\data\. Needs uv (Run.bat offers to install it).
setlocal
set "UV_LINK_MODE=copy"
cd /d "%~dp0.."

where uv >nul 2>nul
if %errorlevel%==0 goto run_uv
if exist "%USERPROFILE%\.local\bin\uv.exe" (
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
  goto run_uv
)
echo uv was not found. Double-click Run.bat once (it offers to install uv), then try again.
goto end

:run_uv
uv run --frozen --project . python examples\make_examples.py

:end
echo.
pause
