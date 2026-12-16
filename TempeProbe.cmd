@echo off
setlocal
cd /d "%~dp0"
if exist "D:\App\anaconda3\condabin\conda.bat" (
    call "D:\App\anaconda3\condabin\conda.bat" activate Tempe
) else (
    call conda activate Tempe
)
if errorlevel 1 goto failed
python gui.py
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
