@echo off
cd /d "D:\AS\AI_Attendance_System\smart-attendance"
echo Starting Flask server...
start "Flask" python app.py
timeout /t 5 /nobreak >nul
echo Starting public tunnel via localhost.run...
echo Your public URLs will appear below:
echo.
ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=60 -R 80:localhost:5000 nokey@localhost.run
pause
