@echo off
cd /d "D:\AS\AI_Attendance_System\smart-attendance"
echo Starting Flask server...
start "Flask" python app.py
timeout /t 5 /nobreak >nul
echo Starting ngrok tunnel on port 5000...
start "ngrok" "%USERPROFILE%\ngrok\ngrok.exe" http 5000 --log=stdout
echo.
echo ngrok dashboard: http://127.0.0.1:4040
echo Find your public URL in the ngrok window.
echo.
pause
