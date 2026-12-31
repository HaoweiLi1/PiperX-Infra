"""Download the released weights the bench fine-tunes from, at the revisions of config/bench.yaml.

    python -m install.weights [pi05] [lawam]

Input: the `release`, `backbone` and `tokenizer` entries of config/bench.yaml. Output under weights/ (a link to the
data drive): the Hugging Face snapshots in `huggingface/`; one folder per base model (`pi05_base`, `lawam_libero`)
whose files link the unchanged snapshot, with `source.json` naming repository and revision; and, for pi0.5,
`paligemma_tokenizer/`, the Transformers tokenizer converted from the public SentencePiece model and checked to
give the same token ids (the Hugging Face PaliGemma repository is gated). Uses no credentials.
"""

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

from src.utils.config import load
from src.utils.paths import HF_HOME, WEIGHTS_DIR

# Token-id check prompts: an instruction with a state string, a plain instruction, unicode and repeated spaces.
CHECK_PROMPTS = (
    "Task: hand the tissue to the person, State: 128 131 7 255;\nAction: ",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "é 中文  two  spaces",
)


def build_tokenizer(settings: dict) -> Path:
    """Download and convert the PaliGemma SentencePiece model; return the tokenizer folder after an id check."""
    import sentencepiece
    from transformers import AutoTokenizer

    target = WEIGHTS_DIR / settings["directory"]
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / "tokenizer.model"
        urllib.request.urlretrieve(settings["url"], source)
        if hashlib.sha256(source.read_bytes()).hexdigest() != settings["sha256"]:
            raise ValueError(f"{settings['url']} does not match the recorded SHA-256")
        (Path(scratch) / "tokenizer_config.json").write_text(json.dumps(
            {"tokenizer_class": "GemmaTokenizer", "add_bos_token": True, "add_eos_token": False}))
        AutoTokenizer.from_pretrained(scratch).save_pretrained(target)
        reference = sentencepiece.SentencePieceProcessor(model_file=str(source))
        converted = AutoTokenizer.from_pretrained(target)
        for prompt in CHECK_PROMPTS:
            if converted(prompt)["input_ids"] != [reference.bos_id(), *reference.encode(prompt)]:
                raise ValueError(f"Converted tokenizer ids differ from SentencePiece for {prompt!r}")
    (target / "source.json").write_text(json.dumps(
        {"source": settings["url"], "source_sha256": settings["sha256"], "replaces": "google/paligemma-3b-pt-224",
         "check": "input_ids equal [bos] + SentencePiece.encode for CHECK_PROMPTS"}, indent=2) + "\n")
    return target


def download(release: dict) -> Path:
    """Fetch one pinned snapshot into the shared cache and return its folder."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(release["repository"], revision=release["revision"], cache_dir=HF_HOME / "hub"))


def link_snapshot(source: Path, link: Path) -> None:
    """Keep the data drive relocatable, even when weights/ itself is a symlink."""
    target = os.path.relpath(source.resolve(strict=True), link.parent.resolve())
    if link.is_symlink():
        link.unlink()
    link.symlink_to(target)


def build_base(model: dict) -> Path:
    """Download one base model and link its files as weights/<base>, with the source beside them."""
    snapshot = download(model["release"])
    if "backbone" in model:
        backbone = model["backbone"]
        link_snapshot(download(backbone), WEIGHTS_DIR / backbone["directory"])
    target = WEIGHTS_DIR / model["base"]
    target.mkdir(parents=True, exist_ok=True)
    for source in sorted(snapshot.iterdir()):
        link_snapshot(source, target / source.name)
    (target / "source.json").write_text(json.dumps(
        {**model["release"], "weights": "linked, unchanged", "backbone": model.get("backbone")}, indent=2) + "\n")
    return target


def main() -> None:
    """Prepare the requested base models (default: both) and the tokenizer pi0.5 needs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", choices=("pi05", "lawam"), help="default: both")
    names = parser.parse_args().models or ["pi05", "lawam"]
    settings = load("bench")
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    WEIGHTS_DIR.resolve(strict=True)  # The data drive must be attached; nothing is written beside a broken link.
    if "pi05" in names and not (WEIGHTS_DIR / settings["tokenizer"]["directory"] / "source.json").exists():
        print(build_tokenizer(settings["tokenizer"]), flush=True)
    for name in names:
        print(build_base(settings[name]), flush=True)


if __name__ == "__main__":
    main()
