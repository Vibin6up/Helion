"""Download real TinyStoriesV2-GPT4 valid split + ~10M-word train prefix into .gitignore'd data/."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

VALID_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
TRAIN_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
EOT = "<|endoftext|>"


def _download_bytes(url: str, dst: Path, max_bytes: int | None = None) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "helion-corpus-fetcher/1.0"})
    if max_bytes is not None:
        req.add_header("Range", f"bytes=0-{max_bytes - 1}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
            if max_bytes is not None and total >= max_bytes:
                break
    return total


def _truncate_at_eot(path: Path) -> tuple[int, int, int]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    last_idx = text.rfind(EOT)
    if last_idx > 0:
        text = text[: last_idx + len(EOT)] + "\n"
        path.write_text(text, encoding="utf-8")
    words = len(text.split())
    stories = text.count(EOT)
    return len(text.encode("utf-8")), words, stories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-mb", type=int, default=55, help="Approx MiB of TinyStories train (~10M words @ 55 MiB)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_path = out_dir / "tinystories_valid.txt"
    if args.force or not val_path.exists() or val_path.stat().st_size < 1_000_000:
        print(f"Downloading {VALID_URL} -> {val_path} ...")
        _download_bytes(VALID_URL, val_path, max_bytes=None)
    vb, vw, vs = _truncate_at_eot(val_path)
    print(f"valid: {vb / (1024*1024):.2f} MiB | {vw:,} words | {vs:,} stories")

    train_path = out_dir / "tinystories_10m_train.txt"
    target_bytes = args.train_mb * 1024 * 1024
    if args.force or not train_path.exists() or train_path.stat().st_size < target_bytes // 2:
        print(f"Streaming {args.train_mb} MiB prefix of {TRAIN_URL} -> {train_path} ...")
        _download_bytes(TRAIN_URL, train_path, max_bytes=target_bytes)
    tb, tw, ts = _truncate_at_eot(train_path)
    print(f"train: {tb / (1024*1024):.2f} MiB | {tw:,} words | {ts:,} stories")


if __name__ == "__main__":
    main()
