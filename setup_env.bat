@echo off
rem -------------------------------------------------------
rem setup_env.bat - prepare Python 3.12 environment for baitest
rem -------------------------------------------------------

rem 1. Verify Python 3.12 is installed
python --version 2>nul | findstr /i "3.12" >nul
if errorlevel 1 (
    echo [ERROR] Python 3.12 is not found on PATH.
    echo Please download and install Python 3.12 from https://www.python.org/downloads/windows/
    echo Make sure to check "Add Python 3.12 to PATH" during installation.
    exit /b 1
) else (
    echo [OK] Python 3.12 detected.
)

rem 2. Ensure uv (fast Python package manager) is available
uv --version >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing uv via pip...
    pip install uv
) else (
    echo [OK] uv is already installed.
)

rem 3. Create (or reuse) a local virtual environment using uv
rem uv automatically creates a .venv folder when running "uv pip" commands

rem 4. Install project dependencies from requirements.txt
uv pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    exit /b 1
) else (
    echo [OK] All dependencies installed successfully.
)

rem 5. Optional: run the application to verify the setup
rem Uncomment the line below if you want the script to launch the UI automatically
rem uv run python app.py

echo Setup complete. You can now launch the app with:
echo   uv run python app.py
pause
