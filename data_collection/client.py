"""Client of the independent recording service (scripts.data_collection.recorder) on its loopback port.

Input: the control stream ID and task text. Output: the service's JSON reply
(``ok`` false is a refusal); an unreachable service raises OSError.
"""

from src.utils.config import load
from src.utils.jsonio import request_json

URL = f"http://127.0.0.1:{load('ports')['recorder']}"
# Replies wait while the service opens the dataset, seconds.
CONTROL_TIMEOUT_S = 20.0


def status() -> dict:
    """Return the service's recording state: idle, recording or finalizing, the dataset and the last error."""
    return request_json(URL + "/status", None, timeout=2.0)


def start(label: str, stream_id: str) -> dict:
    """Ask the service to open one episode with this task text."""
    return request_json(URL + "/start", dict(label=label, stream_id=stream_id), timeout=CONTROL_TIMEOUT_S)


def stop(stream_id: str) -> dict:
    """Ask the service to close the open episode and save it."""
    return request_json(URL + "/stop", dict(stream_id=stream_id), timeout=CONTROL_TIMEOUT_S)
