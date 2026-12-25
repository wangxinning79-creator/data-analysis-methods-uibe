# -*- coding: utf-8 -*-
"""从 hf-mirror 下载基础模型权重（带断点续传与重试）。

用法：
  python code/12_fetch_foundation.py dinov2-small
  python code/12_fetch_foundation.py dinov2-base
  python code/12_fetch_foundation.py clip-vit-b32
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "foundation")
os.makedirs(CACHE, exist_ok=True)

ITEMS = {
    "dinov2-small": [
        ("https://hf-mirror.com/facebook/dinov2-small/resolve/main/config.json", "dinov2-small/config.json"),
        ("https://hf-mirror.com/facebook/dinov2-small/resolve/main/preprocessor_config.json", "dinov2-small/preprocessor_config.json"),
        ("https://hf-mirror.com/facebook/dinov2-small/resolve/main/model.safetensors", "dinov2-small/model.safetensors"),
    ],
    "dinov2-base": [
        ("https://hf-mirror.com/facebook/dinov2-base/resolve/main/config.json", "dinov2-base/config.json"),
        ("https://hf-mirror.com/facebook/dinov2-base/resolve/main/preprocessor_config.json", "dinov2-base/preprocessor_config.json"),
        ("https://hf-mirror.com/facebook/dinov2-base/resolve/main/model.safetensors", "dinov2-base/model.safetensors"),
    ],
    "clip-vit-b16": [
        ("https://hf-mirror.com/openai/clip-vit-base-patch16/resolve/main/config.json", "clip-vit-b16/config.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json", "clip-vit-b16/preprocessor_config.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch16/resolve/main/tokenizer.json", "clip-vit-b16/tokenizer.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch16/resolve/main/vocab.json", "clip-vit-b16/vocab.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch16/resolve/main/merges.txt", "clip-vit-b16/merges.txt"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch16/resolve/main/special_tokens_map.json", "clip-vit-b16/special_tokens_map.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch16/resolve/main/tokenizer_config.json", "clip-vit-b16/tokenizer_config.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch16/resolve/main/pytorch_model.bin", "clip-vit-b16/pytorch_model.bin"),
    ],
    "clip-vit-b32": [
        ("https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/config.json", "clip-vit-b32/config.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/preprocessor_config.json", "clip-vit-b32/preprocessor_config.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/tokenizer.json", "clip-vit-b32/tokenizer.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/vocab.json", "clip-vit-b32/vocab.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/merges.txt", "clip-vit-b32/merges.txt"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/special_tokens_map.json", "clip-vit-b32/special_tokens_map.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/tokenizer_config.json", "clip-vit-b32/tokenizer_config.json"),
        ("https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/pytorch_model.bin", "clip-vit-b32/pytorch_model.bin"),
    ],
}


def download(url, dst_dir, name, tries=10):
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, name)
    for t in range(1, tries + 1):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                     "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                total = r.headers.get("Content-Length")
                total = int(total) + have if total else None
                with open(dst, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1024 * 512)
                        if not chunk:
                            break
                        f.write(chunk)
            size = os.path.getsize(dst)
            if total is None or size >= total:
                print(f"OK   {name}  {size/1e6:.1f} MB", flush=True)
                return True
            print(f"  try{t}: {size/1e6:.1f}/{total/1e6:.1f} MB, 续传", flush=True)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:
                print(f"OK   {name}  {have/1e6:.1f} MB (已完整)", flush=True)
                return True
            print(f"  try{t}: HTTPError {e} (已有 {have/1e6:.1f} MB)", flush=True)
            time.sleep(2)
        except Exception as e:
            print(f"  try{t}: {type(e).__name__} {e} (已有 {have/1e6:.1f} MB)", flush=True)
            time.sleep(2)
    return False


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "dinov2-small"
    if key == "all":
        keys = list(ITEMS)
    else:
        keys = [key]
    ok = True
    for k in keys:
        d = os.path.join(CACHE, k)
        for url, rel in ITEMS[k]:
            if not download(url, d, os.path.basename(rel)):
                ok = False
    print("ALL OK" if ok else "SOME FAILED", "->", CACHE)


if __name__ == "__main__":
    main()
