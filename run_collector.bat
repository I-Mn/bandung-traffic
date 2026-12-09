
@echo off
setlocal

REM Project directory
set "PROJECT_DIR=%~dp0"

REM Python executable
set "PYTHON=C:\Users\MSI GAMING\AppData\Local\Programs\Python\Python312\python.exe"

REM Create log directory if necessary
if not exist "%PROJECT_DIR%logs" mkdir "%PROJECT_DIR%logs"

REM Switch to project directory
cd /d "%PROJECT_DIR%" || exit /b 1

REM Record collection start
echo. >> "%PROJECT_DIR%logs\collector.log"
echo ========================================== >> "%PROJECT_DIR%logs\collector.log"
echo START: %date% %time% >> "%PROJECT_DIR%logs\collector.log"

REM Execute collector
"%PYTHON%" "%PROJECT_DIR%scripts\collect_traffic_expanded.py" >> "%PROJECT_DIR%logs\collector.log" 2>&1

REM Capture exit code
set "EXIT_CODE=%ERRORLEVEL%"

REM Record collection completion
echo END: %date% %time% - Exit code: %EXIT_CODE% >> "%PROJECT_DIR%logs\collector.log"
echo ========================================== >> "%PROJECT_DIR%logs\collector.log"

exit /b %EXIT_CODE%
