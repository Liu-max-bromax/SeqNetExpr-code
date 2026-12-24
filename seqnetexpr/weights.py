"""Fetch the published encoder snapshot to the user's Hugging Face cache."""

import argparse
import hashlib
import json
from pathlib import Path

ENCODERS = json.loads(Path(__file__).with_name("encoders.json").read_text(encoding="utf-8"))


def verify(directory, files):
    for name, info in files.items():
        path = Path(directory) / name
        if path.stat().st_size != info["bytes"]:
            raise ValueError(f"Unexpected size for {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != info["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")


def fetch(encoder, offline=False, *, with_loader=False):
    spec = ENCODERS[encoder]
    if not spec["revision"] or not spec["files"]:
        raise ValueError(f"Historical version unavailable. See https://huggingface.co/{spec['repo']}")
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "vocab.txt", "*.model", *spec["files"]]
    if with_loader:
        # The frozen comparison encoders require their original provider code.
        # Staging only downloads these files. Review before running extraction.
        patterns.extend(["*.py", "*.txt", "*.bpe", "*.tiktoken"])
    path = snapshot_download(
        repo_id=spec["repo"], revision=spec["revision"], local_files_only=offline,
        allow_patterns=patterns,
    )
    required = ["config.json"]
    if encoder in ("nt", "agront"):
        required.extend(["vocab.txt", "tokenizer_config.json"])
    for filename in required:
        if not (Path(path) / filename).is_file():
            raise FileNotFoundError(filename)
    if len(spec["files"]) > 1:
        index = json.loads((Path(path) / "pytorch_model.bin.index.json").read_text())
        if set(index["weight_map"].values()) != set(spec["files"]):
            raise ValueError("Shard index does not match the manifest")
    verify(path, spec["files"])
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=ENCODERS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--list-only", action="store_true", help="Show provenance without downloading")
    args = parser.parse_args()
    if args.list_only:
        print(json.dumps(ENCODERS[args.encoder], indent=2))
    else:
        fetch(args.encoder, args.offline)
        print(f"Verified {args.encoder} at {ENCODERS[args.encoder]['revision']}")
