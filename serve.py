"""Program-form entry point (manifest "entry_point": "serve.py"): the same TeacherPolicy the class form
("policy.teacher:TeacherPolicy") serves, behind a keep-alive copy of the judged image's class server.

Why: the image's class server (rc_runtime/server.py, release rc-policy-v13) is a ThreadingHTTPServer whose
handler speaks HTTP/1.0, so every POST /act opens a new TCP connection (~1,200 per repetition). The judged
runner has a 5 s connect timeout and no /act retry, so one failed connect ends the repetition
(policy_timeout). This program serves the identical routes over HTTP/1.1 keep-alive: one connection carries
the whole repetition.

What is copied verbatim from rc_runtime/server.py (v13) and rc_runtime/loader.py: /healthz, /readyz (ready,
contract, schema_version, capabilities, error + error_code with the same fixed messages), POST /act (503
before ready, Content-Length parsing, 400 on bad JSON, rc_sdk.contract.observation_error, 500 on act()
failure or a non-JSON action, the {episode_id, step, action} body and the X-RC-Episode-Id / X-RC-Step
headers), 404 bodies, the background load thread (import -> TeacherPolicy() -> load()), the per-request log
line and the optional TLS of rc_sdk.transport.

What differs, and only this:
  * protocol_version "HTTP/1.1": the connection stays open between requests (every response already
    carries Content-Length);
  * TCP_NODELAY on each accepted socket, and status line + headers + body leave in ONE write (otherwise
    the two writes of BaseHTTPRequestHandler wait ~40 ms on Nagle + delayed ACK on a kept-alive socket);
  * no server idle timeout, no per-socket timeout and no max-requests close: the client (httpx,
    keepalive_expiry 5 s) is the only side that retires an idle connection, so a reuse never races a close;
  * keep-alive hygiene: a response sent without reading the request body (404 / 503 on POST) first
    drains a well-formed Content-Length body; a request whose body cannot be delimited (bad or negative
    Content-Length, Transfer-Encoding) is answered as before and then the connection is closed
    ("Connection: close"); this never happens with the runner's client;
  * one "[rc_runtime] [serve] connection #N" log line per accepted TCP connection (the keep-alive evidence;
    the [rc_runtime] prefix keeps it, like the per-request lines, out of the dashboard policy log).
"""
from __future__ import annotations

import importlib
import json
import os
import signal
import socket
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler
from typing import Any, Dict, Optional

from rc_sdk.contract import CAPABILITIES, CONTRACT, SCHEMA_VERSION, observation_error
from rc_sdk.policy import Policy
from rc_sdk.transport import PolicyHTTPServer, tls_server_context

ENTRY_MODULE, ENTRY_ATTR = "policy.teacher", "TeacherPolicy"  # what the class form's manifest named

# rc_runtime/loader.py ERROR_MESSAGES: /readyz error_code -> its short fixed /readyz error string.
ERROR_MESSAGES = {
    "entry_import_failed": "entry point import failed",
    "entry_not_policy": "entry point is not a Policy",
    "entry_factory_failed": "entry point factory failed",
    "load_failed": "policy failed to load",
}


class StartupError(Exception):
    """rc_runtime.loader.RuntimeStartupError, the part /readyz uses (code -> fixed message)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail

    @property
    def message(self) -> str:
        return ERROR_MESSAGES.get(self.code, self.code)


def _guard(code: str, fn, *args):
    """Run fn; any exception except KeyboardInterrupt becomes StartupError(code) (loader.resolve_policy)."""
    try:
        return fn(*args)
    except BaseException as exc:  # SystemExit etc. in team code must not kill the loader
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise StartupError(code, f"{type(exc).__name__}: {exc}") from exc


def load_policy() -> Policy:
    """The class form's load_policy(): loader.resolve_policy(ENTRY_MODULE, ENTRY_ATTR) + loader.run_load."""
    module = _guard("entry_import_failed", importlib.import_module, ENTRY_MODULE)
    try:
        target = getattr(module, ENTRY_ATTR)
    except AttributeError as exc:
        raise StartupError("entry_not_policy", f"module {ENTRY_MODULE!r} has no attribute {ENTRY_ATTR!r}") from exc
    if isinstance(target, type) and not issubclass(target, Policy):
        raise StartupError("entry_not_policy", f"{ENTRY_ATTR} is a class but not a Policy subclass")
    if not isinstance(target, type) and not callable(target):
        raise StartupError("entry_not_policy", f"{ENTRY_ATTR} is neither a Policy subclass nor callable")
    policy = _guard("entry_factory_failed", target)
    if not isinstance(policy, Policy):
        raise StartupError("entry_not_policy", f"{ENTRY_ATTR}() returned {type(policy).__name__}, not a Policy")
    try:
        policy.load()
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise StartupError("load_failed", f"{type(exc).__name__}") from exc
    return policy


class _Handler(BaseHTTPRequestHandler):
    server: "KeepAliveServer"
    protocol_version = "HTTP/1.1"  # CHANGED: keep-alive (BaseHTTPRequestHandler defaults to HTTP/1.0)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[rc_runtime] {self.address_string()} {fmt % args}", flush=True)

    def _send_json(self, status: int, body: Dict[str, Any],
                   extra_headers: Optional[Dict[str, str]] = None) -> None:
        payload = json.dumps(body).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            if self.close_connection:  # ADDED: tell the client the connection ends with this response
                self.send_header("Connection", "close")
            # CHANGED: end_headers() + wfile.write(payload) were two socket writes; status line, headers and
            # body now leave in one write (end_headers() is exactly: append CRLF, flush_headers()).
            if self.request_version != "HTTP/0.9" and hasattr(self, "_headers_buffer"):
                self._headers_buffer.append(b"\r\n" + payload)
                self.flush_headers()
            else:
                self.end_headers()
                self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError) as exc:
            # The runner closed the connection (budget cut, step limit) before the response was
            # written. Expected, not an error: one line instead of a socketserver traceback.
            self.close_connection = True
            print(f"[rc_runtime] client closed the connection before the {status} response "
                  f"to {self.command} {self.path} ({type(exc).__name__})", flush=True)

    # ADDED (keep-alive hygiene): with HTTP/1.0 the server closed the socket after every response, so an
    # unread request body did not matter. On a kept-alive connection it would be parsed as the next request.
    def _body_length(self) -> Optional[int]:
        """The request body length when it can be delimited, else None (and the connection will close)."""
        if self.headers.get("Transfer-Encoding"):
            return None
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None
        return length if length >= 0 else None

    def _discard_body(self) -> None:
        length = self._body_length()
        if length is None:
            self.close_connection = True
            return
        try:
            while length > 0:
                chunk = self.rfile.read(min(length, 1 << 16))
                if not chunk:
                    break
                length -= len(chunk)
        except OSError:
            pass
        if length > 0:
            self.close_connection = True

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._send_json(200, {})
        elif self.path == "/readyz":
            body: Dict[str, Any] = {
                "ready": self.server.ready.is_set(),
                "contract": CONTRACT,
                "schema_version": SCHEMA_VERSION,
                "capabilities": dict(CAPABILITIES),
            }
            err = self.server.load_error
            if err is not None:
                body["error"] = err.message
                body["error_code"] = err.code
            self._send_json(200, body)
        else:
            self._send_json(404, {"error": f"no route {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/act":
            self._discard_body()  # ADDED
            self._send_json(404, {"error": f"no route {self.path}"})
            return
        if not self.server.ready.is_set():
            self._discard_body()  # ADDED
            self._send_json(503, {"error": "not ready; weights still loading"})
            return
        if self._body_length() is None:  # ADDED: the body cannot be delimited -> close after the reply
            self.close_connection = True
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0:
                raise ValueError("Content-Length must be nonnegative")
            envelope = json.loads(self.rfile.read(length) or b"{}")
        except (BrokenPipeError, ConnectionResetError) as exc:
            self.close_connection = True
            print(f"[rc_runtime] client closed the connection while sending the request body "
                  f"of {self.command} {self.path} ({type(exc).__name__})", flush=True)
            return
        except ValueError as exc:
            self._send_json(400, {"error": f"invalid JSON body: {exc}"})
            return
        error = observation_error(envelope)
        if error:
            self._send_json(400, {"error": error})
            return
        episode_id, step = envelope["episode_id"], envelope["step"]
        try:
            action = self.server.policy.act(envelope)
        except Exception as exc:
            self._send_json(500, {"error": f"policy act() failed: {exc}"})
            return
        try:
            json.dumps(action)
        except (TypeError, ValueError) as exc:
            print(f"[rc_runtime] /act step {step}: action is not JSON-serializable: {exc}", flush=True)
            self._send_json(500, {"error": f"action is not JSON-serializable: {exc}"})
            return
        self._send_json(200, {"episode_id": episode_id, "step": step, "action": action},
                        {"X-RC-Episode-Id": str(episode_id), "X-RC-Step": str(step)})


class KeepAliveServer(PolicyHTTPServer):
    """rc_runtime.server.RuntimeServer (ThreadingHTTPServer + background load thread) + TCP_NODELAY."""

    daemon_threads = True

    def __init__(self, host: str, port: int, loader, *, tls_context=None) -> None:
        super().__init__((host, port), _Handler, tls_context=tls_context)
        self.loader = loader
        self.policy: Optional[Policy] = None
        self.ready = threading.Event()
        self.load_error: Optional[StartupError] = None
        self.connections = 0
        self._count_lock = threading.Lock()
        self._load_thread = threading.Thread(target=self._load, daemon=True)

    def get_request(self):
        sock, addr = super().get_request()
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # CHANGED: no Nagle wait per /act
        except OSError:
            pass
        with self._count_lock:
            self.connections += 1
            n = self.connections
        print(f"[rc_runtime] [serve] connection #{n} from {addr[0]}:{addr[1]}", flush=True)  # dashboard strips [rc_runtime]
        return sock, addr

    def _load(self) -> None:
        try:
            policy = self.loader()
        except Exception as exc:
            err = exc if isinstance(exc, StartupError) else StartupError("load_failed", type(exc).__name__)
            print(f"[rc_runtime] startup FAILED ({err.code}); full diagnostic follows:", flush=True)
            cause = err.__cause__ or err
            traceback.print_exception(type(cause), cause, cause.__traceback__)
            self.load_error = err
            return
        self.policy = policy
        self.ready.set()
        print("[rc_runtime] ready", flush=True)

    def start_load(self) -> None:
        self._load_thread.start()


def main() -> int:
    port = int(os.environ.get("RC_POLICY_PORT") or os.environ.get("RC_PORT") or 8080)
    os.environ.setdefault("RC_WEIGHTS_DIR", "/weights")
    try:
        tls_context = tls_server_context(os.environ)
    except ValueError as exc:
        print(f"[rc_runtime] policy TLS configuration error: {exc}", flush=True)
        return 75
    server = KeepAliveServer("0.0.0.0", port, load_policy, tls_context=tls_context)  # listen first, then load
    server.start_load()
    transport = "HTTPS" if tls_context else "HTTP"
    print(f"[serve] serving {transport}/1.1 keep-alive contract {CONTRACT}, schema {SCHEMA_VERSION}, on port "
          f"{port} ({ENTRY_MODULE}:{ENTRY_ATTR})", flush=True)

    def _stop(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
