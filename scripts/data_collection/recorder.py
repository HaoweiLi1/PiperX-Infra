"""Episode recording service on a loopback port: start, stop and status over HTTP.

Routes: GET /status; POST /start {"label": str, "dataset": optional str}, /stop {}. One episode at a time
(data_collection/recorder.py) from the camera caches of the views in config/recording.yaml and the servo's
rows, added to the LeRobot dataset under datasets/original/. The label is the episode's task text. A start is
refused unless every view and the arm are fresh. Run as a station unit
(scripts/station.sh start recorder): python -m scripts.data_collection.recorder.
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from data_collection.recorder import Recorder
from src.camera.cameras import cache_readers
from src.robot.telemetry import read_history
from src.utils.config import load
from src.utils.paths import ORIGINAL_DIR


def handle(recorder: Recorder, method: str, path: str, payload: dict) -> dict:
    """Apply one request to the recorder and return its JSON reply."""
    if method == "GET" and path == "/status":
        return dict(ok=True, recording=recorder.status())
    if method == "POST" and path == "/start":
        label = payload.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Enter the episode's task")
        directory = recorder.begin(label.strip(), payload.get("dataset"))
        return dict(ok=True, path=str(directory), recording=recorder.status())
    if method == "POST" and path == "/stop":
        if not recorder.finish():
            raise ValueError("No recording is open")
        return dict(ok=True, recording=recorder.status())
    return dict(ok=False, error=f"Unknown route {method} {path}")


def main():
    """Serve the recording routes until SIGINT, then save an open episode and close the dataset.

    After a failed save the process exits with status 1 and the reason on stderr.
    """
    recorder = Recorder(cache_readers(), read_history, ORIGINAL_DIR)

    class Handler(BaseHTTPRequestHandler):
        """HTTP handler passing each request to handle() and replying with its JSON."""
        def do_GET(self):
            """Answer a GET route."""
            self.reply("GET", {})

        def do_POST(self):
            """Answer a POST route with its JSON body."""
            length = int(self.headers.get("Content-Length", 0))
            self.reply("POST", json.loads(self.rfile.read(length) or b"{}"))

        def reply(self, method, payload):
            """Send the route's result as JSON: 200 when ok, 400 for a refusal."""
            try:
                value = handle(recorder, method, self.path, payload)
            except ValueError as exc:
                value = dict(ok=False, error=str(exc))
            body = json.dumps(value).encode()
            self.send_response(200 if value["ok"] else 400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            """Keep per-request lines out of the service log."""
            pass

    # Station units stop with SIGINT, which ends serve_forever through KeyboardInterrupt. Request threads are
    # daemons: a client that sends nothing must not hold the stop. recorder.close() orders it with the starts.
    server = ThreadingHTTPServer(("127.0.0.1", load("ports")["recorder"]), Handler)
    try:
        with server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        recorder.close()
    if recorder.failed is not None:
        raise SystemExit(recorder.failed)


if __name__ == "__main__":
    main()
