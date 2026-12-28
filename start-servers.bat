@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE="
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "PYTHON_EXE=%VIRTUAL_ENV%\Scripts\python.exe"
if not defined PYTHON_EXE if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PYTHON_EXE=%CONDA_PREFIX%\python.exe"
if not defined PYTHON_EXE if exist "%~dp0..\noc-career-mapper-venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0..\noc-career-mapper-venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%USERPROFILE%\anaconda3\envs\tf\python.exe" set "PYTHON_EXE=%USERPROFILE%\anaconda3\envs\tf\python.exe"
if not defined PYTHON_EXE for /f "delims=" %%P in ('where python.exe 2^>nul') do if not defined PYTHON_EXE set "PYTHON_EXE=%%P"
if not defined PYTHON_EXE (
    echo ERROR: Python was not found. Complete the setup in README.md.
    goto :failed
)

if not exist "dataset\noc_2021_version_1.0_-_elements (1).csv" (
    echo ERROR: The NOC dataset is missing from the dataset folder.
    goto :failed
)
if not exist "models\all-mpnet-base-v2\modules.json" (
    echo ERROR: The local model is missing. Follow the model download instructions in README.md.
    goto :failed
)
where node.exe >nul 2>&1
if errorlevel 1 (
    echo ERROR: Node.js was not found. Install Node.js and npm.
    goto :failed
)
where npm.cmd >nul 2>&1
if errorlevel 1 (
    echo ERROR: npm was not found. Install Node.js and npm.
    goto :failed
)
if not exist "frontend\node_modules\vite\bin\vite.js" (
    echo ERROR: Frontend dependencies are missing. Run npm install in the frontend folder.
    goto :failed
)

echo Checking Python dependencies using "%PYTHON_EXE%"...
"%PYTHON_EXE%" -c "import fastapi, uvicorn, multipart, pandas, sklearn, sentence_transformers, PyPDF2"
if errorlevel 1 (
    echo ERROR: Python dependencies are unavailable for the selected interpreter.
    echo Install them with: "%PYTHON_EXE%" -m pip install -r backend\requirements.txt
    goto :failed
)

"%PYTHON_EXE%" -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 12650))" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Port 8000 is unavailable. A server may already be running.
    echo Close the conflicting application and try again.
    goto :failed
)

echo Building the React frontend...
pushd "%~dp0frontend"
call npm run build
set "BUILD_EXIT=%ERRORLEVEL%"
popd
if not "%BUILD_EXIT%"=="0" (
    echo ERROR: Frontend build failed.
    goto :failed
)

start "NOC Career Mapper - API" /D "%~dp0" "%ComSpec%" /k ""%PYTHON_EXE%" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"
if errorlevel 1 (
    echo ERROR: Could not start the API window.
    goto :failed
)
echo The server window was launched. Open http://127.0.0.1:8000/ once it is ready.
echo Close the server window to stop the application.
exit /b 0

:failed
echo.
pause
exit /b 1
