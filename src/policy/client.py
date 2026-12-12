"""Client of a policy server (bench.server): one observation in, the model's actions out.

Input: the observation of `src.policy.model` (views, state and task text). Output: the (horizon, 7) actions
of the reply. The transport is OpenPI's WebSocket client with msgpack arrays (external/openpi, client package
only); the metadata the server sends on connection is the checkpoint's contract.
"""

from __future__ import annotations

import urllib.request

import numpy as np


class PolicyClient:
    """One connection to a policy server; a connection is one episode of the served model."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000, *, sampling_seed: int | None = None):
        """Connect after a health check; `sampling_seed` fixes the noise of every prediction of this episode."""
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        self.random = np.random.default_rng(sampling_seed) if sampling_seed is not None else None
        # Fail clearly before the client's unbounded connection wait.
        with urllib.request.urlopen(f"http://{host}:{port}/healthz", timeout=5):
            pass
        self.client = WebsocketClientPolicy(host=host, port=port)
        self.metadata = self.client.get_server_metadata()

    def infer(self, observation: dict) -> np.ndarray:
        """Return the finite nonempty (horizon, 7) actions of one observation."""
        inputs = dict(observation)
        if self.random is not None:
            inputs["sampling_seed"] = int(self.random.integers(np.iinfo(np.int64).max))
        actions = np.asarray(self.client.infer(inputs)["actions"], dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("The server must return a nonempty finite (horizon, 7) action array")
        return actions

    def close(self):
        """Close the socket of the upstream client."""
        self.client._ws.close()
