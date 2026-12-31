"""Authenticated stdlib HTTP boundary. Errors are explicit and traceback logged."""

import base64
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
from pathlib import Path
import re
import stat
import threading
from urllib.parse import unquote, urlsplit
from .storage import contained


def password_file(path):
    path = Path(path)
    if path.stat().st_mode & stat.S_IROTH:
        raise ValueError("Password file must not be world-readable")
    password = path.read_bytes().strip()
    if not password or b"\n" in password or b"\r" in password:
        raise ValueError("Password must be one nonempty line")
    return password


def server(address, engine, catalog, password, static=None, *, connection_timeout=30, max_connections=64):
    static = Path(static) if static is not None else Path(__file__).parent / "static"

    class Handler(BaseHTTPRequestHandler):
        timeout = connection_timeout
        protocol_version = "HTTP/1.1"
        server_version = "H3Demo"

        def log_message(self, fmt, *args):
            # Avoid credentials, prompts, filenames and attacker-controlled URLs in access logs.
            logging.info("HTTP %s", self.command)

        def json(self, status, value, headers=None):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if headers:
                for name, value in headers.items():
                    self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def authenticated(self):
            auth = self.headers.get("Authorization")
            if auth is None or not auth.startswith("Basic "):
                return False
            if (
                re.fullmatch(
                    r"(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?", auth[6:]
                )
                is None
            ):
                return False
            raw = base64.b64decode(auth[6:], validate=True)
            if b":" not in raw:
                return False
            # Mobile copy-paste often adds a trailing space; the generated password has none.
            return hmac.compare_digest(raw.split(b":", 1)[1].strip(), password)

        def body(self):
            # Transport bound, independent of the model token limit.
            length = self.length(4 * 1024 * 1024)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Truncated JSON body")

            def invalid(value):
                raise ValueError(f"Non-finite JSON number: {value}")

            value = json.loads(raw, parse_constant=invalid)
            if not isinstance(value, dict):
                raise ValueError("JSON body must be an object")
            return value

        def length(self, maximum):
            if self.headers.get("Transfer-Encoding") is not None:
                raise ValueError("Transfer-Encoding is unsupported; send Content-Length")
            values = self.headers.get_all("Content-Length")
            if values is None or len(values) != 1 or not values[0].isdigit():
                raise ValueError("Exactly one numeric Content-Length is required")
            length = int(values[0])
            if not 0 < length <= maximum:
                raise ValueError("Body exceeds size limit or is empty")
            return length

        def send_file(self, path):
            size = path.stat().st_size
            start, end = 0, size - 1
            status = 200
            byte_range = self.headers.get("Range")
            if byte_range is not None:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range)
                if match is None or not any(match.groups()):
                    self.json(
                        416, {"error": "Invalid byte range"}, {"Content-Range": f"bytes */{size}"}
                    )
                    return
                left, right = match.groups()
                if left:
                    start = int(left)
                    end = min(int(right), size - 1) if right else size - 1
                else:
                    start = max(0, size - int(right))
                if not 0 <= start <= end < size:
                    self.json(
                        416,
                        {"error": "Unsatisfiable byte range"},
                        {"Content-Range": f"bytes */{size}"},
                    )
                    return
                status = 206
            content_type = mimetypes.guess_type(path.name)[0]
            if content_type is None:
                content_type = "application/octet-stream"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self'; script-src 'self'; "
                "img-src 'self' blob:; media-src 'self' blob:; "
                "object-src 'none'; frame-ancestors 'none'",
            )
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(1024**2, remaining))
                    if not chunk:
                        raise ValueError("File truncated during response")
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def dispatch(self):
            try:
                if not self.authenticated():
                    self.close_connection = True
                    self.json(
                        401,
                        {"error": "Authentication required"},
                        {"WWW-Authenticate": 'Basic realm="H3 Demo", charset="UTF-8"'},
                    )
                    return
                if (
                    self.command in ("POST", "DELETE")
                    and self.headers.get("X-Requested-With") != "h3demo"
                ):
                    self.close_connection = True
                    self.json(403, {"error": "X-Requested-With: h3demo required"})
                    return
                path = unquote(urlsplit(self.path).path)
                if "\x00" in path or "\\" in path or any(p in (".", "..") for p in path.split("/")):
                    raise ValueError("Invalid path")
                if self.command in ("GET", "HEAD"):
                    if path == "/api/config":
                        value = dict(catalog)
                        value["tasks"] = {
                            name: engine.runtime.checkpoint(
                                "ref2va" if name == "ref2va" else "fl2va"
                            )
                            for name in ("t2va", "fl2va", "ref2va")
                        }
                        self.json(200, value)
                    elif path == "/api/status":
                        self.json(200, engine.status())
                    elif path == "/api/jobs":
                        self.json(200, {"jobs": engine.history()})
                    elif re.fullmatch("/api/jobs/[a-f0-9]{32}", path):
                        self.json(200, engine.get(path.split("/")[3]))
                    elif re.fullmatch("/api/jobs/[a-f0-9]{32}/video", path):
                        self.send_file(engine.file(path.split("/")[3], "video"))
                    elif re.fullmatch("/api/jobs/[a-f0-9]{32}/inputs/[0-9]+", path):
                        parts = path.split("/")
                        self.send_file(engine.file(parts[3], "input", int(parts[5])))
                    elif path in ("/", "/index.html", "/app.js", "/style.css"):
                        self.send_file(contained(static, "index.html" if path == "/" else path[1:]))
                    else:
                        self.json(404, {"error": "Route not found"})
                elif self.command == "POST":
                    if path == "/api/uploads":
                        if self.headers.get("X-Filename") is None:
                            raise ValueError("X-Filename is required (never used as a path)")
                        value = engine.uploads.store(
                            self.rfile, self.length(200 * 1024**2), self.headers["Content-Type"]
                        )
                        self.json(201, value)
                    elif path == "/api/plan":
                        self.json(200, engine.planning(self.body()))
                    elif path == "/api/jobs":
                        self.json(201, {"id": engine.enqueue(self.body())})
                    elif re.fullmatch("/api/jobs/[a-f0-9]{32}/delete", path):
                        self.json(200, engine.delete(path.split("/")[3]))
                    else:
                        self.close_connection = True
                        self.json(404, {"error": "Route not found"})
                elif self.command == "DELETE" and re.fullmatch("/api/jobs/[a-f0-9]{32}", path):
                    self.json(200, engine.cancel(path.split("/")[3]))
                else:
                    self.json(405, {"error": "Method not allowed"})
            except Exception as exc:
                logging.exception("HTTP request failed")
                self.close_connection = True
                status = 400 if isinstance(exc, (ValueError, KeyError, TypeError)) else 500
                if isinstance(exc, FileNotFoundError):
                    status = 404
                self.json(status, {"error": str(exc)})

        do_GET = do_HEAD = do_POST = do_DELETE = do_PUT = do_PATCH = do_OPTIONS = dispatch

    class BoundedServer(ThreadingHTTPServer):
        def __init__(self):
            self.slots = threading.BoundedSemaphore(max_connections)
            super().__init__(address, Handler)

        def process_request(self, request, client_address):
            if not self.slots.acquire(blocking=False):
                logging.warning("HTTP connection limit reached; closing connection")
                self.shutdown_request(request)
                return
            try:
                super().process_request(request, client_address)
            except Exception:
                self.slots.release()
                logging.exception("Failed to start HTTP connection handler")
                raise

        def process_request_thread(self, request, client_address):
            try:
                super().process_request_thread(request, client_address)
            finally:
                self.slots.release()

    return BoundedServer()
