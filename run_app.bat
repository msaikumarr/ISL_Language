@echo off
rem Start the ISL -> English web app on this computer and open it in the browser.
rem Double-click this file, or run it from a terminal. Close this window to stop the app.
rem Extra options are passed on, e.g.:  run_app.bat --backend claude

cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Creating the Python environment ^(first run only^)...
    python -m venv venv || goto :error
)

venv\Scripts\python.exe -c "import gradio, transformers, mediapipe, imageio_ffmpeg" 2>nul
if errorlevel 1 (
    echo Installing the required packages ^(first run only, takes a few minutes^)...
    venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error
)

set GLOG_minloglevel=2
echo Starting the app - it opens in your browser at http://localhost:7860
echo The first translation downloads the language model ^(about 3 GB^), later ones are faster.
venv\Scripts\python.exe app.py --inbrowser %*
pause
goto :eof

:error
echo.
echo Something went wrong - see the messages above.
pause
