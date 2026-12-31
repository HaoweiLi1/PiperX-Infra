"""Episode statistics from recorded camera timestamps (s), worker sequences and native SDK frame indices."""


class CaptureQuality:
    """Accumulate observed gaps and repeats per stream. A skipped index alone cannot identify the cause."""

    def __init__(self):
        self.frames = 0
        self.previous = {}
        self.counts = {}
        self.peak_spread_ms = 0.0
        self.peak_depth_ms = {}

    def add(self, sample):
        cameras = sample["cameras"]
        stamps = [camera["color_monotonic_s"] for camera in cameras.values()]
        self.peak_spread_ms = max(self.peak_spread_ms, (max(stamps) - min(stamps)) * 1000)
        for view, camera in cameras.items():
            paired = "depth_monotonic_s" in camera
            if paired:
                if camera.get("pairing") == "device":
                    skew_ms = (camera["depth_device_stamp_us"] - camera["color_device_stamp_us"]) / 1000
                else:
                    skew_ms = (camera["depth_monotonic_s"] - camera["color_monotonic_s"]) * 1000
                self.peak_depth_ms[view] = max(self.peak_depth_ms.get(view, 0), abs(skew_ms))
            previous = self.previous.get(view)
            for field, name in (("sequence", "worker"), ("color_frame_index", "rgb"), ("depth_frame_index", "depth")):
                if name == "depth" and not paired:
                    continue
                key = f"{view}/{name}"
                if key not in self.counts:
                    self.counts[key] = dict(skipped=0, repeated=0, resets=0, missing=0)
                counts = self.counts[key]
                if camera.get(field) is None:
                    counts["missing"] += 1
                    continue
                if previous is None or previous.get(field) is None:
                    continue
                delta = camera[field] - previous[field]
                if previous["stream_id"] != camera["stream_id"] or delta < 0:
                    counts["resets"] += 1
                elif delta == 0:
                    counts["repeated"] += 1
                else:
                    counts["skipped"] += delta - 1
        self.previous = cameras
        self.last_s = sample["sample_monotonic_s"]
        if not self.frames:
            self.first_s = self.last_s
        self.frames += 1

    def summary(self):
        elapsed = self.last_s - self.first_s
        return dict(frames=self.frames, fps=(self.frames - 1) / elapsed if elapsed else None,
                    peak_spread_ms=self.peak_spread_ms, peak_depth_ms=self.peak_depth_ms.copy(),
                    streams={key: value.copy() for key, value in self.counts.items()})
