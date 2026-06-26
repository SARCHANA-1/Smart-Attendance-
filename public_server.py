import subprocess, threading, time, sys, os, signal, re

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Kill old tunnel url file
for f in ['tunnel_url.txt', 'tunnel.pid']:
    try: os.remove(f)
    except: pass

# Start Flask
flask = subprocess.Popen(
    [sys.executable, 'app.py'],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT
)

def stream(proc, prefix):
    for line in iter(proc.stdout.readline, b''):
        text = line.decode('utf-8', errors='replace').strip()
        if text:
            print(f'[{prefix}] {text}', flush=True)

threading.Thread(target=stream, args=(flask, 'Flask'), daemon=True).start()

# Wait for Flask to start
time.sleep(5)

# Start SSH tunnel with retries
url = None
for attempt in range(3):
    print(f'[Tunnel] Connecting... (attempt {attempt+1})', flush=True)
    tunnel = subprocess.Popen(
        ['ssh', '-o', 'StrictHostKeyChecking=no', '-o', 'ServerAliveInterval=60',
         '-R', '80:localhost:5000', 'nokey@localhost.run'],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    for line in iter(tunnel.stdout.readline, b''):
        text = line.decode('utf-8', errors='replace').strip()
        if text:
            print(f'[Tunnel] {text}', flush=True)
            m = re.search(r'https://[^\s]+\.lhr\.life', text)
            if m:
                url = m.group()
                with open('tunnel_url.txt', 'w') as f:
                    f.write(url)
                print(f'\n*** PUBLIC URL: {url} ***', flush=True)
                break
    if url:
        break
    tunnel.terminate()
    time.sleep(3)

if not url:
    print('Failed to establish tunnel', flush=True)
    flask.terminate()
    sys.exit(1)

# Keep running
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print('\nShutting down...', flush=True)
    tunnel.terminate()
    flask.terminate()
    sys.exit(0)
