"""HTTPS and secure-WebSocket server of the Quest teleoperation page.

One port serves the page (`webpage/quest/`) and the `wss://` controller stream, so the headset accepts
the self-signed certificate once. The certificate is generated locally on first run and never stored
in the repository.

Headset to server: `{"type": "controllers", "left": {...}, "right": {...}, "head_quaternion": {...}}`
every frame; positions are WebXR local-floor metres, quaternions (x, y, z, w).
Server to headset: `{"type": "status", ...}` for the in-headset panel and
`{"type": "haptic", "hand": "right", "intensity": 0.5, "duration_ms": 60}`.
"""

import asyncio
from dataclasses import dataclass, field
import json
import mimetypes
from pathlib import Path
import ssl
import subprocess
import threading
import time
from typing import Any

import numpy as np

from src.utils.paths import REPO_ROOT

WEB_DIR = REPO_ROOT / "webpage/quest"
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/gltf+json", ".gltf")


@dataclass
class ControllerState:
    """One tracked controller: pose, trigger travel (0 to 1), grip and buttons."""

    position: np.ndarray
    quaternion: np.ndarray
    trigger: float = 0.0
    squeeze: bool = False
    buttons: dict[str, bool] = field(default_factory=dict)

    def pressed(self, name: str) -> bool:
        """Return whether the named button is down."""
        return bool(self.buttons.get(name, False))


def parse_quaternion(data: Any) -> np.ndarray | None:
    """Return a unit quaternion (x, y, z, w) from the page's JSON, or None when it is not one."""
    if not isinstance(data, dict):
        return None
    try:
        quaternion = np.array([data[key] for key in ("x", "y", "z", "w")], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        return None
    norm = np.linalg.norm(quaternion)
    return quaternion / norm if norm > 1e-6 else None


def parse_controller(data: Any) -> ControllerState | None:
    """Return a tracked controller with finite pose and trigger from the page's JSON, else None."""
    if not isinstance(data, dict) or data.get("tracked") is not True:
        return None
    try:
        position = np.array([data["position"][key] for key in ("x", "y", "z")], dtype=float)
        trigger = float(data.get("trigger", 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    quaternion = parse_quaternion(data.get("quaternion"))
    buttons = data.get("buttons", {})
    if (
        position.shape != (3,)
        or not np.all(np.isfinite(position))
        or quaternion is None
        or not np.isfinite(trigger)
        or not 0 <= trigger <= 1
        or not isinstance(buttons, dict)
    ):
        return None
    pressed = {str(name): value is True for name, value in buttons.items()}
    return ControllerState(
        position,
        quaternion,
        trigger,
        pressed.get("squeeze", False) or data.get("gripActive") is True,
        pressed,
    )


def ensure_tls_certificate(directory: Path) -> tuple[Path, Path]:
    """Return the certificate and key in directory, generating a self-signed pair on first use."""
    certificate, key = directory / "cert.pem", directory / "key.pem"
    if certificate.exists() and key.exists():
        return certificate, key
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-sha256",
            "-days",
            "3650",
            "-keyout",
            str(key),
            "-out",
            str(certificate),
            "-subj",
            "/CN=piperx-infra-quest-teleop",
        ],
        check=True,
        capture_output=True,
    )
    key.chmod(0o600)
    return certificate, key


class VRServer:
    """Serve the page in a background thread; the control loop reads `latest` and pushes `publish`."""

    def __init__(self, host: str, port: int, tls_directory: Path):
        self.host, self.port = host, port
        self.certificate, self.key = ensure_tls_certificate(tls_directory)
        self._lock = threading.Lock()
        self._controllers: dict[str, ControllerState | None] = {"left": None, "right": None}
        self._head_quaternion: np.ndarray | None = None
        self._last_packet_s = 0.0
        self._controller_client = None
        self.packet_count = 0
        self._clients: set[Any] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._error: OSError | None = None
        self._status: dict[str, Any] = {}

    @property
    def url(self) -> str:
        """Return the address the headset browser opens."""
        return f"https://{self.host}:{self.port}"

    def start(self, timeout_s: float = 10.0) -> None:
        """Start serving; raise when the port cannot be bound."""
        self._thread = threading.Thread(target=self._run, name="vr-server", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout_s):
            raise RuntimeError("The headset page server did not start in time")
        if self._error is not None:
            raise RuntimeError(f"The headset page server failed to start: {self._error}") from self._error

    def stop(self) -> None:
        """Stop serving and wait for the server thread."""
        if self._loop is not None and self._stop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        """Run the server loop; a bind or certificate error is handed to `start`."""
        try:
            asyncio.run(self._serve())
        except OSError as error:  # Includes ssl.SSLError and an address already in use.
            self._error = error
            self._ready.set()

    async def _serve(self) -> None:
        """Serve HTTPS and WebSocket requests until stopped."""
        from websockets.asyncio.server import serve

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=str(self.certificate), keyfile=str(self.key))
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with serve(
            self._handle_ws,
            self.host,
            self.port,
            ssl=context,
            process_request=self._process_http,
            max_size=2**20,
            ping_interval=None,
        ):
            self._ready.set()
            await self._stop.wait()

    def _process_http(self, connection, request):
        """Serve the static page for plain HTTPS requests; let WebSocket upgrades through."""
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        from websockets.datastructures import Headers
        from websockets.http11 import Response

        path = request.path.split("?", 1)[0]
        file_path = (WEB_DIR / ("index.html" if path in ("", "/") else path.lstrip("/"))).resolve()
        if WEB_DIR.resolve() not in file_path.parents or not file_path.is_file():
            return connection.respond(404, "Not found\n")
        body = file_path.read_bytes()
        content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        headers = Headers(
            [
                ("Content-Type", content_type),
                ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store"),
            ]
        )
        return Response(200, "OK", headers, body)

    async def _handle_ws(self, websocket) -> None:
        """Keep the latest controller packet of one headset; forget it when the headset disconnects."""
        from websockets.exceptions import ConnectionClosed

        self._clients.add(websocket)
        try:
            if self._status:
                await websocket.send(json.dumps({"type": "status", **self._status}))
            async for message in websocket:
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict) and data.get("type") == "controllers":
                    left, right = parse_controller(data.get("left")), parse_controller(data.get("right"))
                    head_quaternion = parse_quaternion(data.get("head_quaternion"))
                    with self._lock:
                        self._controller_client = websocket
                        self._controllers = {"left": left, "right": right}
                        self._head_quaternion = head_quaternion
                        self._last_packet_s = time.perf_counter()
                        self.packet_count += 1
        except ConnectionClosed:
            pass  # A dropped headset ends its stream; the control loop holds on the missing packets.
        finally:
            self._clients.discard(websocket)
            with self._lock:
                if self._controller_client is websocket:
                    self._controller_client = None
                    self._controllers = {"left": None, "right": None}
                    self._head_quaternion = None

    def latest(self) -> tuple[ControllerState | None, ControllerState | None, np.ndarray | None, float]:
        """Return left, right, the headset quaternion and the packet age in seconds (inf without one)."""
        with self._lock:
            age = time.perf_counter() - self._last_packet_s if self._last_packet_s else float("inf")
            return self._controllers["left"], self._controllers["right"], self._head_quaternion, age

    def publish(self, message: dict[str, Any]) -> None:
        """Send a JSON message to every connected headset without blocking the caller."""
        if message.get("type") == "status":
            self._status = {key: value for key, value in message.items() if key != "type"}
        if self._loop is None or not self._clients:
            return
        payload = json.dumps(message)

        async def send() -> None:
            """Send to each client; one that closed meanwhile is skipped."""
            from websockets.exceptions import ConnectionClosed

            for client in list(self._clients):
                try:
                    await client.send(payload)
                except ConnectionClosed:
                    pass

        asyncio.run_coroutine_threadsafe(send(), self._loop)

    def haptic(self, hand: str = "right", intensity: float = 0.5, duration_ms: int = 60) -> None:
        """Pulse one controller."""
        self.publish({"type": "haptic", "hand": hand, "intensity": intensity, "duration_ms": duration_ms})
