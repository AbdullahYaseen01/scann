@echo off
REM ============================================================================
REM Smart Product Detection Checkout System
REM Automatic setup and launch - Just double-click!
REM ============================================================================

title Smart Checkout System - Launching...
color 0A
cls

echo.
echo ============================================================================
echo.
echo   SMART PRODUCT DETECTION SYSTEM
echo.
echo   Initializing... Please wait!
echo.
echo ============================================================================
echo.

REM Check if Python is installed
echo [Step 1/2] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] Python not found!
    echo.
    echo Please install Python first from: https://www.python.org/downloads/
    echo Remember: Check "Add Python to PATH" during installation
    echo.
    pause
    exit /b 1
)

echo [OK] Python is ready
echo.

REM Install dependencies from requirements.txt
echo [Step 2/2] Installing dependencies...
echo This may take 2-5 minutes on first run...
echo.

python -m pip install --upgrade pip --quiet >nul 2>&1

python -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install dependencies
    echo.
    echo Try this manually:
    echo   pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo [OK] All dependencies installed
echo.

echo ============================================================================
echo.
echo   Setup Complete! Starting Smart Checkout System...
echo.
echo ============================================================================
echo.
echo   CONTROLS:
echo   - Press ENTER to scan a product
echo   - Press 'q' to generate receipt and checkout
echo   - Press 'ESC' to close the system
echo.
echo ============================================================================
echo.

REM Run the main scanning application directly (no GUI needed)
python scan_and_detect_yolo.py

if errorlevel 1 (
    echo.
    echo ERROR: Application failed to start
    echo.
    pause
)
