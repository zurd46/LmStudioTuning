"""Tuning-Sweep fuer qwen3.8-27b Q4_K_M auf RTX PRO 4500 (32 GB).

Ziel: maximale Generierungsgeschwindigkeit bei maximaler Kontextlaenge (262144).
Jede Konfiguration wird als Per-Modell-Default-Config geschrieben, das Modell neu
geladen und identisch vermessen. Ergebnisse landen zeilenweise in results.jsonl.
"""
import json, io, os, subprocess, sys, time
import bench

LMS = r"C:\Users\zurdw119\.cache\lm-studio\bin\lms.exe"
CFG = (r"C:\Users\zurdw119\.cache\lm-studio\.internal\user-concrete-model-default-config"
       r"\tuning\Qwen3.8-27B-Q4KM-GGUF\Qwen3.8-27B-Q4_K_M.gguf.json")
MODEL_KEY = "qwen3.8-27b-q4km"
IDENT = "bench"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")
MAXCTX = 262144

def kv(v):
    return {"checked": v is not None, "value": v or "f16"}

def write_cfg(ctx=MAXCTX, kcache="q8_0", vcache="q8_0", eval_batch=1024, offload=1,
              parallel=1, flash=None, mtp=False, draft_max=2, draft_min=0,
              draft_prob=0.75, mmap=None, keep_in_mem=None, threads=None):
    fields = [
        {"key": "llm.load.contextLength", "value": ctx},
        {"key": "llm.load.numParallelSessions", "value": parallel},
        {"key": "llm.load.llama.acceleration.offloadRatio", "value": offload},
        {"key": "llm.load.llama.evalBatchSize", "value": eval_batch},
        {"key": "llm.load.llama.kCacheQuantizationType", "value": kv(kcache)},
        {"key": "llm.load.llama.vCacheQuantizationType", "value": kv(vcache)},
        {"key": "llm.load.llama.speculativeDecoding.draftMtp", "value": bool(mtp)},
        {"key": "llm.load.llama.speculativeDecoding.draftSimple", "value": False},
        {"key": "llm.load.llama.speculativeDecoding.draftMaxTokens", "value": draft_max},
        {"key": "llm.load.llama.speculativeDecoding.draftMinTokens", "value": draft_min},
        {"key": "llm.load.llama.speculativeDecoding.draftMinContinueProbability", "value": draft_prob},
    ]
    if flash is not None:
        fields.append({"key": "llm.load.llama.flashAttention", "value": bool(flash)})
    if mmap is not None:
        fields.append({"key": "llm.load.llama.tryMmap", "value": bool(mmap)})
    if keep_in_mem is not None:
        fields.append({"key": "llm.load.llama.keepModelInMemory", "value": bool(keep_in_mem)})
    if threads is not None:
        fields.append({"key": "llm.load.llama.cpuThreadPoolSize", "value": threads})
    io.open(CFG, "w", encoding="utf-8").write(json.dumps(
        {"preset": "", "operation": {"fields": []}, "load": {"fields": fields}}, indent=2))

def sh(args, timeout=900):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")

def vram_mib():
    rc, out = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], 60)
    try:
        return int(out.strip().splitlines()[0])
    except Exception:
        return None

def load():
    sh([LMS, "unload", "--all"], 600)
    time.sleep(2)
    rc, out = sh([LMS, "load", MODEL_KEY, "--identifier", IDENT, "-y"], 900)
    # Nur der Erfolgstext zaehlt. Ein rc == 0 trotz Fehler (wie bei den MTP- und
    # V-Cache-Fehlschlaegen in Runde 1) darf nicht als Erfolg gewertet werden,
    # sonst landen Messungen eines gar nicht geladenen Modells in results.jsonl.
    ok = "loaded successfully" in out
    secs = None
    for tok in out.replace("s.", "s ").split():
        if tok.endswith("s") and tok[:-1].replace(".", "").isdigit():
            secs = float(tok[:-1])
    return ok, secs, out[-300:]

SHORT = ("Erklaere in genau fuenf Saetzen, wie ein KV-Cache in einem "
         "Transformer-Modell funktioniert.")

def measure(runs=2, deep_tokens=16000):
    res = {}
    gens = []
    for _ in range(runs):
        r = bench.run(IDENT, SHORT, max_tokens=256, temperature=0.0)
        if r.get("tok_s"):
            gens.append(r)
    if gens:
        best = max(gens, key=lambda x: x["tok_s"])
        res["gen_tok_s"] = round(best["tok_s"], 2)
        res["gen_tok_s_all"] = [round(g["tok_s"], 2) for g in gens]
        res["ttft_s"] = round(best["ttft_s"], 3) if best["ttft_s"] else None
    if deep_tokens:
        p = bench.prompt_of_tokens(deep_tokens)
        d = bench.run(IDENT, p + "\n\nFasse den Text in einem Satz zusammen.",
                      max_tokens=128, temperature=0.0)
        if d.get("tok_s"):
            res["deep_prompt_tokens"] = d["prompt_tokens"]
            res["deep_gen_tok_s"] = round(d["tok_s"], 2)
            res["deep_ttft_s"] = round(d["ttft_s"], 2) if d["ttft_s"] else None
            if d["ttft_s"] and d["prompt_tokens"]:
                res["prefill_tok_s"] = round(d["prompt_tokens"] / d["ttft_s"], 1)
    return res

CONFIGS = [
    # KV-Cache bleibt in allen Konfigurationen auf q8_0 (Vorgabe).
    ("baseline-262k-q8kv",        dict()),
    ("kv-q8-flash-on",            dict(flash=True)),
    ("kv-q8-flash-off",           dict(flash=False)),
    ("evalbatch-512",             dict(eval_batch=512)),
    ("evalbatch-2048",            dict(eval_batch=2048)),
    ("evalbatch-4096",            dict(eval_batch=4096)),
    ("mtp-on-draft2",             dict(mtp=True, draft_max=2)),
    ("mtp-on-draft4",             dict(mtp=True, draft_max=4)),
    ("mtp-on-draft6-prob0.6",     dict(mtp=True, draft_max=6, draft_prob=0.6)),
    ("parallel-2",                dict(parallel=2)),
    ("mmap-off-keepinmem",        dict(mmap=False, keep_in_mem=True)),
    ("ctx-32k-referenz",          dict(ctx=32768)),
    # Wiederholungen zur Absicherung des MTP-Befunds
    ("baseline-wdh",              dict()),
    ("mtp-on-draft2-wdh",         dict(mtp=True, draft_max=2)),
    ("baseline-wdh2",             dict()),
    ("mtp-on-draft2-wdh2",        dict(mtp=True, draft_max=2)),
]

if __name__ == "__main__":
    only = sys.argv[1:] or None
    out = io.open(OUT, "a", encoding="utf-8")
    for name, kwargs in CONFIGS:
        if only and name not in only:
            continue
        print("### " + name, flush=True)
        write_cfg(**kwargs)
        t0 = time.time()
        ok, secs, tail = load()
        rec = {"config": name, "params": kwargs, "loaded": ok, "load_s": secs}
        if not ok:
            rec["error"] = tail.strip()[-200:]
        else:
            time.sleep(2)
            rec["vram_mib"] = vram_mib()
            try:
                rec.update(measure())
            except Exception as e:
                rec["bench_error"] = "%s: %s" % (type(e).__name__, e)
        rec["total_s"] = round(time.time() - t0, 1)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec), flush=True)
    out.close()
    print("SWEEP FERTIG", flush=True)
