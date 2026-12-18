#!/usr/bin/env python3
"""Resumable multi-connection Hugging Face downloader with LFS SHA-256 verification."""
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
OUT_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "./models/NemoChonk-Nano-95B-A7B-Preview")
CHUNK_SIZE = 32 * 1024 * 1024  # 32 MiB per chunk
WORKERS = 8

WANT = [
    "params.json",
    "tekken.json",
    "consolidated.safetensors.index.json",
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
]


def fetch_tree():
    url = f"https://huggingface.co/api/models/{REPO}/tree/main"
    req = urllib.request.Request(url, headers={"User-Agent": "mistral5-dl/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return {f["path"]: f for f in json.loads(r.read().decode())}


def resolve_url(path: str) -> str:
    url = f"https://huggingface.co/{REPO}/resolve/main/{path}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "mistral5-dl/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.geturl()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_chunk(url: str, start: int, end: int, part_path: Path, expected_len: int):
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "mistral5-dl/1.0", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != expected_len:
                raise IOError(f"short read {len(data)} != {expected_len}")
            with open(part_path, "r+b") as f:
                f.seek(start)
                f.write(data)
            return len(data)
        except Exception as e:
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 30))


def download_file(info: dict):
    name = info["path"]
    size = info["size"]
    lfs_sha = info.get("lfs", {}).get("oid")
    dst = OUT_DIR / name
    if dst.exists() and dst.stat().st_size == size:
        if lfs_sha:
            got = sha256_file(dst)
            if got != lfs_sha:
                print(f"[WARN] {name} failed SHA-256 ({got} != {lfs_sha}); re-downloading...", flush=True)
                dst.unlink()
            else:
                print(f"[SKIP] {name} already complete and SHA-256 verified ({size:,} B)", flush=True)
                return
        else:
            print(f"[SKIP] {name} already complete ({size:,} B)", flush=True)
            return

    url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
    if size <= CHUNK_SIZE:
        print(f"[DL]   {name} ({size/1e6:.2f} MB)...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "mistral5-dl/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        assert len(data) == size, f"{len(data)} != {size}"
        if lfs_sha:
            got = hashlib.sha256(data).hexdigest()
            if got != lfs_sha:
                raise RuntimeError(f"SHA-256 mismatch for {name}: got {got}, expected {lfs_sha}")
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        print(f"[OK]   {name}", flush=True)
        return

    part = dst.with_suffix(dst.suffix + ".part")
    state_file = dst.with_suffix(dst.suffix + ".state")
    done_chunks = set()
    if part.exists() and part.stat().st_size == size and state_file.exists():
        done_chunks = set(json.loads(state_file.read_text()))
    else:
        with open(part, "wb") as f:
            f.seek(size - 1)
            f.write(b"\x00")
        state_file.write_text("[]")

    n_chunks = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
    todo = []
    for idx in range(n_chunks):
        if idx in done_chunks:
            continue
        s = idx * CHUNK_SIZE
        e = min(size - 1, s + CHUNK_SIZE - 1)
        todo.append((idx, s, e, e - s + 1))

    print(
        f"[DL]   {name} ({size/1024**3:.2f} GiB, {len(todo)}/{n_chunks} chunks left, {WORKERS} streams)...",
        flush=True,
    )
    t0 = time.time()
    bytes_done = 0
    last_log = t0

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {}
        for idx, s, e, elen in todo:
            futs[ex.submit(download_chunk, url, s, e, part, elen)] = idx
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            n = fut.result()
            bytes_done += n
            done_chunks.add(idx)
            now = time.time()
            if now - last_log >= 10.0 or len(done_chunks) == n_chunks:
                state_file.write_text(json.dumps(sorted(done_chunks)))
                dt = max(now - t0, 1e-3)
                mbps = (bytes_done / 1e6) / dt
                pct = 100.0 * len(done_chunks) / n_chunks
                print(
                    f"  {name}: {pct:5.1f}% ({len(done_chunks)}/{n_chunks}) | {mbps:6.1f} MB/s",
                    flush=True,
                )
                last_log = now

    if lfs_sha:
        print(f"[HASH] Verifying SHA-256 for {name}...", flush=True)
        got = sha256_file(part)
        if got != lfs_sha:
            # Invalidate corrupt partial + state so next run cleanly re-downloads
            if state_file.exists():
                state_file.unlink()
            if part.exists():
                part.unlink()
            raise RuntimeError(f"SHA-256 mismatch for {name}: got {got}, expected {lfs_sha} (cleared corrupt partial)")
        print(f"[OK]   {name} SHA-256 verified!", flush=True)

    part.replace(dst)
    if state_file.exists():
        state_file.unlink()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tree = fetch_tree()
    for name in WANT:
        if name not in tree:
            raise RuntimeError(f"Missing {name} in HF repo")
        download_file(tree[name])
    print("[ALL DONE] Mistral 5 Nano checkpoint downloaded and verified!", flush=True)


if __name__ == "__main__":
    main()
