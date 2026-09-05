# -*- coding: utf-8 -*-
"""Tuning-Sweep fuer DeepSeek-V4-Flash-0731 UD-Q2_K_XL auf RTX PRO 4500 (32 GB) + 128 GB RAM.

Vorgeschichte: die MXFP4-Variante (156 GB) sprengt RAM+VRAM (160 GB brutto) und hat
die Engine beim Einpagen in den OOM getrieben ("Channel Error"). UD-Q2_K_XL liegt bei
~90 GiB und ist damit vollstaendig resident - der Sweep misst also echte Rechen- und
Bandbreitenlimits statt Plattenlatenz.

Regime dieses Modells:
  * 256 Experten, 6 aktiv pro Token, 43 Layer, MLA-Attention (kv_heads=1).
    Wenig aktive Rechenlast, aber die Gewichte der aktiven Experten liegen ueber die
    vollen 90 GiB verstreut -> Speicherbandbreite ist der Flaschenhals, nicht FLOPs.
  * Nur ~30 GiB VRAM fuer 90 GiB Gewichte -> der Grossteil bleibt im RAM und wird
    ueber PCIe gezogen. offloadRatio entscheidet, welcher Anteil schnell ist.
  * DSpark ist DeepSeeks eigenes Draft-Modell. Bei bandbreitenlimitierter Generierung
    ist spekulatives Decoding der staerkste Einzelhebel, weil mehrere Token pro
    Gewichtsdurchlauf entstehen.
"""
import io, json, os, re, subprocess, sys, time
import bench

LMS = r"C:\Users\zurdw119\.cache\lm-studio\bin\lms.exe"
CFG_ROOT = (r"C:\Users\zurdw119\.cache\lm-studio\.internal"
            r"\user-concrete-model-default-config")
IDENT = "dsbench"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results-deepseek.jsonl")

# Wird von resolve() gefuellt.
MODEL_KEY = None
CFG = None
DRAFT_KEY = None


def sh(args, timeout=3600):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def resolve():
    """Modell-Key, Draft-Key und Pfad der Per-Modell-Default-Config ermitteln.

    Beide Keys stehen fest im Modell-Index: das Hauptmodell als @q2_k_xl (3 Shards),
    der DSpark-Drafter als @q8_0 (eigener Index-Eintrag, gleiche Modellfamilie).
    """
    global MODEL_KEY, CFG, DRAFT_KEY
    MODEL_KEY = "deepseek-v4-flash-0731"
    DRAFT_KEY = "deepseek-v4-flash-0731-dspark"
    rc, out = sh([LMS, "ls"], 300)
    if "deepseek-v4-flash-0731" not in out:
        raise SystemExit("DeepSeek-V4-Flash nicht im Modell-Index:\n" + out)
    ensure_cfg_path()
    return MODEL_KEY, CFG, DRAFT_KEY


def ensure_cfg_path():
    """Falls LM Studio noch keine Config angelegt hat, Pfad aus dem GGUF-Namen bauen."""
    global CFG
    if CFG and os.path.isdir(os.path.dirname(CFG)):
        return CFG
    d = os.path.join(CFG_ROOT, "unsloth", "DeepSeek-V4-Flash-0731-GGUF")
    os.makedirs(d, exist_ok=True)
    CFG = os.path.join(d, "DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf.json")
    return CFG


def kv(v):
    return {"checked": v is not None, "value": v or "f16"}


def write_cfg(ctx=8192, kcache="q8_0", vcache="q8_0", offload=None, kv_gpu=None,
              mmap=None, direct_io=None, keep_in_mem=None, experts=None,
              eval_batch=None, parallel=1, flash=None, threads=None, auto_fit=None,
              draft=False, draft_max=4, draft_min=0, draft_prob=0.75, mtp=False):
    fields = [
        {"key": "llm.load.contextLength", "value": ctx},
        {"key": "llm.load.numParallelSessions", "value": parallel},
        {"key": "llm.load.llama.kCacheQuantizationType", "value": kv(kcache)},
        {"key": "llm.load.llama.vCacheQuantizationType", "value": kv(vcache)},
    ]

    def add(key, value):
        if value is not None:
            fields.append({"key": key, "value": value})

    # autoFit entspricht llama.cpp --fit. Bleibt es an, ueberstimmt LM Studios
    # eigene Platzierung die offloadRatio-Vorgabe; ausserdem kann es den ~11 GB
    # grossen DSpark-Drafter nicht einplanen und laeuft dann ins VRAM-OOM.
    add("llm.load.llama.autoFit", None if auto_fit is None else bool(auto_fit))
    add("llm.load.llama.acceleration.offloadRatio", offload)
    add("llm.load.offloadKVCacheToGpu", None if kv_gpu is None else bool(kv_gpu))
    add("llm.load.llama.tryMmap", None if mmap is None else bool(mmap))
    add("llm.load.llama.tryDirectIO", None if direct_io is None else bool(direct_io))
    add("llm.load.llama.keepModelInMemory", None if keep_in_mem is None else bool(keep_in_mem))
    add("llm.load.numExperts", experts)
    add("llm.load.llama.evalBatchSize", eval_batch)
    add("llm.load.llama.flashAttention", None if flash is None else bool(flash))
    add("llm.load.llama.cpuThreadPoolSize", threads)

    if draft or mtp:
        fields += [
            {"key": "llm.load.llama.speculativeDecoding.draftMtp", "value": bool(mtp)},
            {"key": "llm.load.llama.speculativeDecoding.draftSimple", "value": False},
            {"key": "llm.load.llama.speculativeDecoding.draftMaxTokens", "value": draft_max},
            {"key": "llm.load.llama.speculativeDecoding.draftMinTokens", "value": draft_min},
            {"key": "llm.load.llama.speculativeDecoding.draftMinContinueProbability",
             "value": draft_prob},
        ]
        if draft and DRAFT_KEY:
            fields.append({"key": "llm.load.llama.speculativeDecoding.draftModel",
                           "value": DRAFT_KEY})

    io.open(ensure_cfg_path(), "w", encoding="utf-8").write(json.dumps(
        {"preset": "", "operation": {"fields": []}, "load": {"fields": fields}}, indent=2))


def vram_mib():
    rc, out = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], 60)
    try:
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def ram_free_gb():
    rc, out = sh(["powershell", "-NoProfile", "-c",
                  "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"], 90)
    try:
        return round(int(out.strip().splitlines()[-1]) / 1048576.0, 1)
    except Exception:
        return None


def load(cli=None, timeout=2400):
    """Spekulatives Decoding wird ueber die CLI gesetzt, nicht ueber die Config-Datei.

    Die CLI ist hier der dokumentierte Weg (--speculative-draft-simple erwartet
    ausdruecklich ein --speculative-draft-model) und macht den Aufruf im Log
    nachvollziehbar.
    """
    sh([LMS, "unload", "--all"], 900)
    time.sleep(5)
    t0 = time.time()
    args = [LMS, "load", MODEL_KEY, "--identifier", IDENT, "-y"] + list(cli or [])
    rc, out = sh(args, timeout)
    ok = "loaded successfully" in out
    return ok, round(time.time() - t0, 1), out[-400:]


SHORT = "Erklaere in genau drei Saetzen, was ein Mixture-of-Experts-Modell ist."


def measure(runs=2, gen_tokens=64, deep_tokens=2000):
    """Erster Lauf ist Warmup (Caches, erste Expertenzugriffe) und wird verworfen."""
    res = {}
    warm = bench.run(IDENT, SHORT, max_tokens=32, temperature=0.0)
    res["warmup_tok_s"] = round(warm["tok_s"], 2) if warm.get("tok_s") else None

    gens = []
    for _ in range(runs):
        r = bench.run(IDENT, SHORT, max_tokens=gen_tokens, temperature=0.0)
        if r.get("tok_s"):
            gens.append(r)
    if gens:
        best = max(gens, key=lambda x: x["tok_s"])
        res["gen_tok_s"] = round(best["tok_s"], 2)
        res["gen_tok_s_all"] = [round(g["tok_s"], 2) for g in gens]
        res["ttft_s"] = round(best["ttft_s"], 3) if best["ttft_s"] else None
        res["completion_tokens"] = best.get("completion_tokens")

    if deep_tokens:
        p = bench.prompt_of_tokens(deep_tokens)
        d = bench.run(IDENT, p + "\n\nFasse den Text in einem Satz zusammen.",
                      max_tokens=64, temperature=0.0)
        if d.get("tok_s"):
            res["deep_prompt_tokens"] = d["prompt_tokens"]
            res["deep_gen_tok_s"] = round(d["tok_s"], 2)
            res["deep_ttft_s"] = round(d["ttft_s"], 2) if d["ttft_s"] else None
            if d["ttft_s"] and d["prompt_tokens"]:
                res["prefill_tok_s"] = round(d["prompt_tokens"] / d["ttft_s"], 1)
    return res


# Reihenfolge nach erwartetem Hebel. Erst klaeren, wie viel Gewicht ins VRAM geht,
# dann KV-Platzierung, dann spekulatives Decoding, zuletzt Feinjustage.
# Messbefund vor dem Sweep (siehe TUNING-DEEPSEEK.md): die deepseek4-Architektur
# laeuft in llama.cpp 2.31.2 CPU-only. Weder "--gpu 0.25/0.5" noch autoFit=false mit
# explizitem offloadRatio bringen ein Layer ins VRAM (2.2 GB statt erwarteter ~25 GB),
# waehrend ein Kontrollmodell im selben Lauf 29.3 GB belegt. Der Sweep konzentriert
# sich deshalb auf CPU-Bandbreite statt auf GPU-Platzierung.
#
# Jeder Eintrag ist (name, config-kwargs, cli-args).
DSPARK = ["--speculative-draft-simple", "--speculative-draft-model",
          "deepseek-v4-flash-0731@q8_0"]

CONFIGS = [
    # Referenz
    ("ds-base-4k",              dict(ctx=4096), []),
    # Offload-Negativbefund einmal sauber protokollieren, statt ihn zu behaupten
    ("ds-offload-0.25-belegt",  dict(ctx=4096, auto_fit=False, offload=0.25), []),
    ("ds-offload-cli-max",      dict(ctx=4096), ["--gpu", "max"]),
    # CPU-Threads: 16 echte Kerne, 32 Threads via SMT
    ("ds-threads8",             dict(ctx=4096, threads=8), []),
    ("ds-threads16",            dict(ctx=4096, threads=16), []),
    ("ds-threads24",            dict(ctx=4096, threads=24), []),
    ("ds-threads32",            dict(ctx=4096, threads=32), []),
    # Weniger aktive Experten: direkter Hebel auf die pro Token gelesene
    # Gewichtsmenge und damit auf die Speicherbandbreite. Kostet Qualitaet.
    ("ds-experts4",             dict(ctx=4096, experts=4), []),
    ("ds-experts2",             dict(ctx=4096, experts=2), []),
    # Spekulatives Decoding via DSpark - bei Bandbreitenlimit der staerkste Hebel,
    # weil mehrere Token pro Gewichtsdurchlauf entstehen. draft-max ist durch
    # dspark_block_size=5 gedeckelt, hoehere Werte klemmt llama.cpp mit Warnung.
    ("ds-dspark-d2",            dict(ctx=4096), DSPARK + ["--speculative-draft-max-tokens", "2"]),
    ("ds-dspark-d3",            dict(ctx=4096), DSPARK + ["--speculative-draft-max-tokens", "3"]),
    ("ds-dspark-d5",            dict(ctx=4096), DSPARK + ["--speculative-draft-max-tokens", "5"]),
    # Negativprobe: das 0731-Checkpoint hat keinen MTP-Head, nur einen DSpark-Drafter.
    ("ds-mtp-negativprobe",     dict(ctx=4096), ["--speculative-draft-mtp"]),
    # Batch und KV
    ("ds-evalbatch-512",        dict(ctx=4096, eval_batch=512), []),
    ("ds-evalbatch-2048",       dict(ctx=4096, eval_batch=2048), []),
    ("ds-kv-f16",               dict(ctx=4096, kcache=None, vcache=None), []),
    ("ds-flash-on",             dict(ctx=4096, flash=True), []),
    # Parallelitaet: LM Studio setzt hier per Default 4, was pro Anfrage bremsen kann
    ("ds-parallel1",            dict(ctx=4096, parallel=1), []),
    # Kontext-Kosten
    ("ds-ctx32k",               dict(ctx=32768), []),
    # Streuungsabschaetzung
    ("ds-base-4k-wdh",          dict(ctx=4096), []),
    # Nachtrag: Paging-Verhalten bei 90 GiB in 119 GiB RAM. mmap laesst Windows
    # Seiten verwalten, keepModelInMemory zwingt alles fest in den Arbeitsspeicher.
    ("ds-mmap-off",             dict(ctx=4096, mmap=False), []),
    ("ds-keep-in-mem",          dict(ctx=4096, keep_in_mem=True), []),
    ("ds-gpu-off",              dict(ctx=4096), ["--gpu", "off"]),
]

if __name__ == "__main__":
    mk, cfg, dk = resolve()
    print("Modell: %s\nDraft:  %s\nConfig: %s\n" % (mk, dk, ensure_cfg_path()), flush=True)

    only = sys.argv[1:] or None
    out = io.open(OUT, "a", encoding="utf-8")
    for name, kwargs, cli in CONFIGS:
        if only and name not in only:
            continue
        print("### " + name, flush=True)
        write_cfg(**kwargs)
        t0 = time.time()
        ok, secs, tail = load(cli=cli)
        rec = {"config": name, "model": MODEL_KEY, "params": kwargs, "cli": cli,
               "loaded": ok, "load_s": secs}
        if not ok:
            rec["error"] = tail.strip()[-300:]
        else:
            time.sleep(3)
            rec["vram_mib"] = vram_mib()
            rec["ram_free_gb"] = ram_free_gb()
            try:
                rec.update(measure())
            except Exception as e:
                rec["bench_error"] = "%s: %s" % (type(e).__name__, e)
            rec["vram_mib_after"] = vram_mib()
        rec["total_s"] = round(time.time() - t0, 1)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec), flush=True)
    out.close()
    print("SWEEP FERTIG", flush=True)
