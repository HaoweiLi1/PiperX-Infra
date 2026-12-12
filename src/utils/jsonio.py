"""Serialize NumPy observations to JSON without changing values or units."""

import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


import numpy as np


def json_value(value):
    """Convert NumPy observation values to JSON without changing precision."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def atomic_write_json(path, value, *, indent: int | None = 2) -> None:
    """Write value as JSON so that a reader sees the old file or the new one, never a partial write.

    NaN and infinity are rejected. Missing parent directories are created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(value, indent=indent, ensure_ascii=False, allow_nan=False)
    temporary.write_text(text + "\n")
    os.replace(temporary, path)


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
