@echo off
setlocal

cd /d "C:\Users\marya\Documents\GusteauBot Recommendation Cloud"

echo ==========================================
echo GUSTEAUBOT - REACT FRONTEND SETUP
echo ==========================================

if not exist "frontend\package.json" (
    echo Creating React + Vite project...
    call npm create vite@latest frontend -- --template react --no-interactive
    if errorlevel 1 exit /b 1
) else (
    echo React project already exists. Skipping creation.
)

cd /d "C:\Users\marya\Documents\GusteauBot Recommendation Cloud\frontend"

echo Installing frontend dependencies...
call npm install
if errorlevel 1 exit /b 1

echo.
echo ==========================================
echo FRONTEND SETUP COMPLETED
echo ==========================================
echo Run with: npm run dev
