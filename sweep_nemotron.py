# -*- coding: utf-8 -*-
"""Tuning-Sweep fuer NVIDIA Nemotron 3.5 Lightning 30B-A3B (Q4_K_M).

Anderes Kaliber als Qwen3.8: MoE mit 3B aktiven Parametern, Hybrid-Architektur
(nemotron_h_moe, ueberwiegend Mamba/SSM-Layer), max. Kontext 1 048 576.

Zwei Unterschiede zum Qwen-Sweep:
  * KV-Cache wird NICHT auf q8_0 festgenagelt. Bei einer Mamba-Hybrid-MoE ist
    unklar, ob Quantisierung greift oder schadet -> f16 und q8_0 im Vergleich.
  * Kontext wird als Leiter bis 1 048 576 gefahren, um die Obergrenze auf
    32 GB VRAM zu finden.
"""
import io, json, os, sys, time
import sweep

MODEL = "nvidia-nemotron-3.5-lightning-30b-a3b"
CFG = (r"C:\Users\zurdw119\.cache\lm-studio\.internal\user-concrete-model-default-config"
       r"\lmstudio-community\NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF"
       r"\NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_K_M.gguf.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results-nemotron.jsonl")

# sweep.py auf dieses Modell umbiegen
sweep.MODEL_KEY = MODEL
sweep.CFG = CFG
sweep.OUT = OUT

CONFIGS = [
    # Kontext-Leiter mit f16-KV (Default) - wo ist die Grenze auf 32 GB?
    ("nemo-ctx-131k-f16",      dict(ctx=131072,  kcache=None, vcache=None)),
    ("nemo-ctx-262k-f16",      dict(ctx=262144,  kcache=None, vcache=None)),
    ("nemo-ctx-524k-f16",      dict(ctx=524288,  kcache=None, vcache=None)),
    ("nemo-ctx-1m-f16",        dict(ctx=1048576, kcache=None, vcache=None)),
    # KV-Quantisierung gegen f16, bei gleichem Kontext
    ("nemo-ctx-262k-q8",       dict(ctx=262144,  kcache="q8_0", vcache="q8_0")),
    ("nemo-ctx-1m-q8",         dict(ctx=1048576, kcache="q8_0", vcache="q8_0")),
    # MTP - unterstuetzt das Modell spekulatives Decoding?
    ("nemo-mtp-draft2",        dict(ctx=262144,  kcache=None, vcache=None, mtp=True, draft_max=2)),
    ("nemo-mtp-draft4",        dict(ctx=262144,  kcache=None, vcache=None, mtp=True, draft_max=4)),
    # Restliche Stellschrauben
    ("nemo-evalbatch-2048",    dict(ctx=262144,  kcache=None, vcache=None, eval_batch=2048)),
    ("nemo-parallel-2",        dict(ctx=262144,  kcache=None, vcache=None, parallel=2)),
    # Wiederholung zur Streuungsabschaetzung
    ("nemo-ctx-262k-f16-wdh",  dict(ctx=262144,  kcache=None, vcache=None)),
    # Absicherung des KV-Befunds bei maximalem Kontext
    ("nemo-ctx-1m-f16-wdh",    dict(ctx=1048576, kcache=None, vcache=None)),
    ("nemo-ctx-1m-q8-wdh",     dict(ctx=1048576, kcache="q8_0", vcache="q8_0")),
    ("nemo-ctx-1m-f16-wdh2",   dict(ctx=1048576, kcache=None, vcache=None)),
    ("nemo-ctx-1m-q8-wdh2",    dict(ctx=1048576, kcache="q8_0", vcache="q8_0")),
]

if __name__ == "__main__":
    only = sys.argv[1:] or None
    out = io.open(OUT, "a", encoding="utf-8")
    for name, kwargs in CONFIGS:
        if only and name not in only:
            continue
        print("### " + name, flush=True)
        sweep.write_cfg(**kwargs)
        t0 = time.time()
        ok, secs, tail = sweep.load()
        rec = {"config": name, "model": MODEL, "params": kwargs, "loaded": ok, "load_s": secs}
        if not ok:
            rec["error"] = tail.strip()[-220:]
        else:
            time.sleep(2)
            rec["vram_mib"] = sweep.vram_mib()
            try:
                rec.update(sweep.measure())
            except Exception as e:
                rec["bench_error"] = "%s: %s" % (type(e).__name__, e)
        rec["total_s"] = round(time.time() - t0, 1)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec), flush=True)
    out.close()
    print("SWEEP FERTIG", flush=True)
