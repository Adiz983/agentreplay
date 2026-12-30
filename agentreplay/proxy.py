"""Local recording reverse proxy. Binds to 127.0.0.1; request headers are never written to the trace."""
import json, socketserver, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .adapters import wire

SECRET_HEADERS = ("authorization", "x-api-key", "api-key", "cookie")
SKIP = {"host", "connection", "content-length", "accept-encoding", "transfer-encoding", "keep-alive"}

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):  # a redirect could carry the API key elsewhere
        return None

class LocalServer(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind also calls socket.getfqdn(), which can stall for a long time on macOS
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

def serve(upstream, out, port=8765, redact=True, patterns=(), max_calls=None):
    upstream = upstream.rstrip("/").removesuffix("/v1")
    if not upstream.startswith(("http://", "https://")):
        raise ValueError("--upstream must start with http:// or https://")
    server = LocalServer(("127.0.0.1", port), None)
    server.daemon_threads = False  # let in-flight calls finish
    builder = wire.Builder(out, redact, patterns, "proxy", "proxy")
    opener, guard, count = urllib.request.build_opener(_NoRedirect), threading.Lock(), [0]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, status, body, ctype="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def fail(self, status, message):
            self.reply(status, json.dumps({"error": {"message": f"agentreplay: {message}"}}).encode())

        def forward(self):
            if self.headers.get("Origin"):
                return self.fail(403, "browser requests are not accepted")
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) or None
            path = self.path.split("?")[0].rstrip("/")
            fmt = ("anthropic" if path.endswith("/messages") else
                   "openai" if path.endswith(("/chat/completions", "/responses")) else None)
            fmt = fmt if self.command == "POST" else None
            request = None
            if fmt:
                try:
                    request = json.loads(body)
                    wire.request_parts(fmt, request)
                    if not isinstance(request.get("model"), str):
                        raise ValueError("no model")
                except (ValueError, TypeError, AttributeError):
                    return self.fail(400, "request body is not a supported JSON model request")
                if request.get("stream"):
                    return self.fail(400, "streaming is not supported; set stream to false")
            headers = {k: v for k, v in self.headers.items() if k.lower() not in SKIP}
            with guard:  # scrub the key even if a body echoes it
                if builder.w.redactor:
                    for k, v in headers.items():
                        token = (v.split() or [""])[-1]
                        if k.lower() in SECRET_HEADERS and len(token) >= 8:
                            builder.w.redactor.known.add(token)
            req = urllib.request.Request(upstream + self.path, body, headers, method=self.command)
            start = time.perf_counter()
            try:
                with opener.open(req, timeout=600) as r:
                    status, data, ctype = r.status, r.read(), r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                status, data, ctype = e.code, e.read(), e.headers.get("Content-Type", "application/json")
            except OSError as e:
                status, ctype = 502, "application/json"
                data = json.dumps({"error": {"message": f"upstream unreachable: {e}"}}).encode()
            if fmt:
                ms = round((time.perf_counter() - start) * 1000, 2)
                error = None if status == 200 else f"HTTP {status}: {data.decode(errors='replace')[:500]}"
                try:
                    parsed = wire.parse(fmt, request, json.loads(data) if not error else None, ms, error)
                except ValueError as e:
                    parsed = wire.parse(fmt, request, None, ms, f"unreadable response: {e}")
                with guard:
                    builder.add(parsed)
                    count[0] += 1
                    print(f"recorded call {count[0]}: HTTP {status}, {ms} ms", file=sys.stderr)
            try:
                self.reply(status, data, ctype)
            finally:
                if fmt and max_calls and count[0] >= max_calls:
                    threading.Thread(target=server.shutdown).start()

        do_POST = do_GET = forward

    server.RequestHandlerClass = Handler
    print(f"recording on http://127.0.0.1:{server.server_port} -> {upstream}  (Ctrl+C to stop)",
          file=sys.stderr, flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        with guard:
            builder.finish()
    return count[0]
