#!/usr/bin/env python3
"""Exercise the public raw receive API against a loopback HTTP server."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import threading


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = bytes([0x80, 0xff, 0x00, 0x41, 0xfe])
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = HTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
try:
    root = Path(__file__).resolve().parents[5]
    subprocess.run(
        ["faber", "run", "--target", "clif-jit", "--library-home", str(root / "lib"),
         str(Path(__file__).parent), "--", f"http://127.0.0.1:{server.server_port}/"],
        check=True,
    )
finally:
    server.shutdown()
    thread.join()
    server.server_close()
