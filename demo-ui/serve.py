"""Serve the demo UI: python demo-ui/serve.py [port]"""
import functools
import http.server
import sys
from pathlib import Path

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(Path(__file__).parent))
print(f"http://127.0.0.1:{port}")
http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
