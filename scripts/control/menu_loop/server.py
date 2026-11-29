"""Temporary local pages for agent-driven True Skate menu work.

  /       operator loop: the latest screenshot; click/drag/text become INSTRUCTION lines.
  /watch  live low-res view of the phone, the agent's action log, and a TIP box.

The agent watches stdout (one INSTRUCTION/TIP/STOP line per submission), acts with
agent_menu.py on the rig, and updates RUN_DIR with shoot.sh. The live view proxies
WDA's MJPEG from a local forward (see docs/XR_CONTROL.md). Bind is loopback only.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.request

HERE = Path(__file__).resolve().parent
PAGES = {'/': 'index.html', '/watch': 'watch.html'}


class Handler(BaseHTTPRequestHandler):
    run_dir = None
    mjpeg = None

    def log_message(self, *args):
        pass

    def reply(self, code, body, kind='application/json'):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def file(self, name, kind, default):
        path = self.run_dir/name
        self.reply(200, path.read_bytes() if path.exists() else default, kind)

    def do_GET(self):
        route = self.path.split('?')[0]
        if route in PAGES:
            self.reply(200, (HERE/PAGES[route]).read_bytes(), 'text/html; charset=utf-8')
        elif route == '/shot.png':
            self.file('shot.png', 'image/png', b'')
        elif route == '/state':
            self.file('state.json', 'application/json', b'{"version":0}')
        elif route == '/actions':
            path = self.run_dir/'actions.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []
            self.reply(200, json.dumps(rows[-50:]).encode())
        elif route == '/stream' and self.mjpeg:
            self.stream()
        else:
            self.reply(404, b'{}')

    def stream(self):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{self.mjpeg}/', timeout=5) as upstream:
                self.send_response(200)
                self.send_header('Content-Type', upstream.headers['Content-Type'])
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                while chunk := upstream.read1(65536):
                    self.wfile.write(chunk)
        except (OSError, ValueError):
            pass  # Browser closed the view or the forward is down; the page retries.

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])) or b'{}')
        if self.path == '/instruct':
            print('INSTRUCTION', json.dumps(body), flush=True)
        elif self.path == '/tip':
            print('TIP', json.dumps(body), flush=True)
        elif self.path == '/stop':
            print('STOP', flush=True)
            threading.Thread(target=self.server.shutdown).start()
        else:
            return self.reply(404, b'{}')
        self.reply(200, b'{"ok":true}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--port', type=int, default=8770)
    p.add_argument('--mjpeg-port', type=int, help='local forward of the phone MJPEG (XR1 9100, XR2 9103)')
    args = p.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    Handler.run_dir, Handler.mjpeg = args.run_dir.resolve(), args.mjpeg_port
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print('READY', f'http://127.0.0.1:{args.port}/', flush=True)
    server.serve_forever()
