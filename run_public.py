import subprocess, threading, time, sys, os, signal

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Start Flask
flask = subprocess.Popen([sys.executable, 'app.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

def print_flask():
    for line in flask.stdout:
        print(f'[Flask] {line.decode("utf-8", errors="replace").strip()}')

threading.Thread(target=print_flask, daemon=True).start()
time.sleep(4)

# Start SSH tunnel
tunnel = subprocess.Popen(
    ['ssh', '-o', 'StrictHostKeyChecking=no', '-o', 'ServerAliveInterval=60',
     '-R', '80:localhost:5000', 'nokey@localhost.run'],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT
)

def print_tunnel():
    for line in tunnel.stdout:
        text = line.decode('utf-8', errors='replace').strip()
        print(f'[Tunnel] {text}')
        if 'tunneled with tls termination' in text or '.lhr.life' in text:
            import re
            m = re.search(r'https://[^\s]+\.lhr\.life', text)
            if m:
                print(f'\n*** PUBLIC URL: {m.group()} ***\n')

threading.Thread(target=print_tunnel, daemon=True).start()

print('Server running. Press Ctrl+C to stop.')
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print('\nShutting down...')
    tunnel.terminate()
    flask.terminate()
    sys.exit(0)
