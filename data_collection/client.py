"""Client of the independent recording service (scripts.data_collection.recorder) on its loopback port.

Input: the task text of an episode; output: the service's JSON replies. `status`, `start` and `stop` return
the service reply (``ok`` false is a refusal); an unreachable service raises OSError.
"""

import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.utils.config import load

URL = f"http://127.0.0.1:{load('ports')['recorder']}"
# Replies wait while the service opens the dataset, seconds.
CONTROL_TIMEOUT_S = 20.0


def request_json(url, payload=None, timeout=8.0) -> dict:
    """POST payload as JSON, or GET when payload is None, and return the JSON reply.

    HTTP error bodies are returned too. Connection failures raise OSError.
    """
    request = Request(
        url,
        data=None if payload is None else json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        return json.loads(exc.read())


def status() -> dict:
    """Return the service's recording state: idle, recording or finalizing, the dataset and the last error."""
    return request_json(URL + "/status", None, timeout=2.0)


def start(label: str, dataset: str | None = None) -> dict:
    """Open an episode in the named dataset with this task text."""
    return request_json(URL + "/start", dict(label=label, dataset=dataset), timeout=CONTROL_TIMEOUT_S)


def stop() -> dict:
    """Ask the service to close the open episode and save it."""
    return request_json(URL + "/stop", {}, timeout=CONTROL_TIMEOUT_S)
