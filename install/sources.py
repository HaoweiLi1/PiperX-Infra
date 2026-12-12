"""Restore the third-party sources that install from a pinned git revision, with their recorded patches.

    python -m install.sources

Input: external/sources.json; every entry with `install: git` is cloned to its `path` at its `revision` when the
folder is absent. Output: each such checkout at its recorded revision with its `patches` applied (a patch that is
already applied is left alone). A checkout at another revision is an error; nothing is installed here.
"""

import json
import subprocess

from src.utils.paths import EXTERNAL_DIR, REPO_ROOT


def restore(source: dict) -> None:
    """Clone one source when absent, require its recorded revision and apply its patches once."""
    path = REPO_ROOT / source["path"]
    if not path.exists():
        subprocess.run(["git", "clone", source["url"], str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", source["revision"]], check=True)
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != source["revision"]:
        raise ValueError(f"{path} is at {actual}; external/sources.json records {source['revision']}")
    for patch in source.get("patches", []):
        applied = subprocess.run(["git", "-C", str(path), "apply", "--reverse", "--check", str(REPO_ROOT / patch)],
                                 capture_output=True).returncode == 0
        if not applied:
            subprocess.run(["git", "-C", str(path), "apply", str(REPO_ROOT / patch)], check=True)


def main() -> None:
    """Restore every git-installed source of the manifest."""
    for name, source in json.loads((EXTERNAL_DIR / "sources.json").read_text()).items():
        if source.get("install") == "git":
            restore(source)
            print(f"{name}: {source['path']} at {source['revision'][:12]}", flush=True)


if __name__ == "__main__":
    main()
