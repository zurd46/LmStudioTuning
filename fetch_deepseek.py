# -*- coding: utf-8 -*-
"""Laedt DeepSeek-V4-Flash-0731 UD-Q2_K_XL plus DSpark-Draft in den LM-Studio-Ordner.

Zielpfad ist die Junction D:\\llmmodelle\\unsloth\\DeepSeek-V4-Flash-0731-GGUF,
die physisch auf die NVMe (C:) zeigt. LM Studio indiziert ueber den D:-Pfad,
die Bytes landen auf der schnellen Platte.

UD-Q2_K_XL: ~96.8 GB in 3 Teilen. Passt mit ~90 GiB vollstaendig in RAM+VRAM,
im Gegensatz zur MXFP4-Variante (156 GB), die die Engine in den OOM getrieben hat.
"""
import os, sys, time
from huggingface_hub import snapshot_download

REPO = "unsloth/DeepSeek-V4-Flash-0731-GGUF"
DEST = r"D:\llmmodelle\unsloth\DeepSeek-V4-Flash-0731-GGUF"

PATTERNS = [
    "UD-Q2_K_XL/*.gguf",
    "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf",
    "README.md",
]

if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    t0 = time.time()
    print("Ziel: %s" % DEST, flush=True)
    path = snapshot_download(
        repo_id=REPO,
        local_dir=DEST,
        allow_patterns=PATTERNS,
        max_workers=8,
    )
    dt = time.time() - t0
    total = 0
    for root, _dirs, files in os.walk(DEST):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    print("\nFERTIG in %.1f min - %.1f GB - %s" % (dt / 60.0, total / 1e9, path), flush=True)
