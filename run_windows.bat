@echo off
cd /d "%~dp0"
echo Installing the required packages...
py -m pip install -r requirements.txt
if errorlevel 1 (
  echo Package installation failed. Check your Python installation and internet connection.
  pause
  exit /b 1
)
echo Starting CasaPrice in your browser...
py -m streamlit run app.py
pause
