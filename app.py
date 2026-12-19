"""Local web UI and REST server for Duplicate Listing Finder.

Runs with Python 3.9+ standard library only:
    python3 app.py --port 8000
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from src.service import evaluate_batch_payload, evaluate_pair, get_default_dataset_result


UI_PATH = Path(__file__).resolve().parent / "ui" / "index.html"


class AppRequestHandler(BaseHTTPRequestHandler):
    """Serves the single-page UI and JSON/CSV matching endpoints."""

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request stderr spam during tests; print concise request line.
        pass

    def _send_bytes(self, status: int, content_type: str, payload: bytes, extra_headers: Dict[str, str] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, body: Dict[str, Any]) -> None:
        self._send_bytes(status, "application/json; charset=utf-8", json.dumps(body).encode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            if not UI_PATH.exists():
                self._send_json(404, {"error": "UI file ui/index.html not found."})
                return
            self._send_bytes(200, "text/html; charset=utf-8", UI_PATH.read_bytes())
            return

        if parsed.path == "/api/match":
            try:
                query = parse_qs(parsed.query)
                fresh = query.get("fresh", ["0"])[0] == "1"
                fmt = query.get("format", ["json"])[0]
                data = get_default_dataset_result(fresh=fresh)
                if fmt == "csv":
                    self._send_bytes(
                        200,
                        "text/csv; charset=utf-8",
                        data["groups_csv"].encode("utf-8"),
                        {"Content-Disposition": 'attachment; filename="groups.csv"'},
                    )
                else:
                    self._send_json(200, data)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_json(404, {"error": f"Not found: {parsed.path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/match":
            self._send_json(404, {"error": f"Not found: {parsed.path}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            mode = payload.get("mode", "pair")
            if mode == "pair":
                result = evaluate_pair(payload.get("a", {}), payload.get("b", {}))
            elif mode == "batch":
                result = evaluate_batch_payload(payload)
            else:
                raise ValueError(f"Unsupported mode: {mode!r}")
            self._send_json(200, result)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON payload."})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create configured ThreadingHTTPServer instance."""
    return ThreadingHTTPServer((host, port), AppRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Duplicate Listing Finder local web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    print(f"Duplicate Listing Finder UI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
