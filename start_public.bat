@echo off
cd /d "D:\AS\AI_Attendance_System\smart-attendance"
echo Starting Flask server...
start /B python app.py > flask_output.txt 2>&1
timeout /t 5 /nobreak >nul
echo Starting SSH tunnel...
ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=60 -R 80:localhost:5000 nokey@localhost.run
pause
