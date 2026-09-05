# -*- coding: utf-8 -*-
"""Maximal-Sweep fuer qwen3.8-27b-q4km — Ziel ist ausschliesslich tok/s.

Unterschied zur ersten Runde (sweep.py, TUNING.md): dort galten zwei Vorgaben,
die hier entfallen — Kontext musste auf 262 144 bleiben und der KV-Cache auf q8_0.
Beides ist jetzt frei, und damit oeffnet sich der groessere Teil des Parameterraums.

Vier Bereiche, die in der ersten Runde ungetestet blieben:

  * draftMtpMaxTokens / draftMtpMinTokens — LM Studio hat fuer den MTP-Pfad eigene
    Keys. Der alte Sweep setzte draftMaxTokens und aktivierte gleichzeitig draftMtp,
    hat also moeglicherweise am falschen Regler gedreht. Aussichtsreichster Hebel.
  * KV-Cache f16 gegen q8_0 — q8_0 spart Bandbreite, kostet aber Dequantisierung.
    Bei einem bandbreitenlimitierten dense-Modell nicht offensichtlich, was gewinnt.
  * physicalBatchSize, cpuThreadPoolSize, offloadKVCacheToGpu, tryDirectIO, autoFit.
  * Kontext als freie Variable statt als Randbedingung.

Messregime: die erste Runde zeigte bis zu 4 % Streuung zwischen identischen Laeufen.
Ein Ladevorgang dauert hier nur ~10 s, deshalb werden pro Konfiguration ein Aufwaermlauf
und zehn gewertete Laeufe gefahren; interpretiert wird der Median.

Wichtig fuer die Messguete: waehrend der gewerteten Laeufe darf nichts nebenher die GPU
abfragen. Eine erste Fassung dieses Sweeps pollte nvidia-smi zweimal pro Sekunde als
eigenen Prozess und driftete dadurch von 38.2 auf 30.0 tok/s im Median, bei vervierfachter
Streuung. Takterfassung haengt deshalb an einem separaten, nicht gewerteten Lauf.
"""
import io, json, os, subprocess, sys, time
import bench

LMS = r"C:\Users\zurdw119\.cache\lm-studio\bin\lms.exe"
CFG = (r"C:\Users\zurdw119\.cache\lm-studio\.internal\user-concrete-model-default-config"
       r"\tuning\Qwen3.8-27B-Q4KM-GGUF\Qwen3.8-27B-Q4_K_M.gguf.json")
MODEL_KEY = "qwen3.8-27b-q4km"
IDENT = "qbench"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results-qwen-max.jsonl")

# Treiberseitige Vorbedingung dieser Messreihe (per nvidia-smi in einer
# Administrator-Konsole gesetzt, ueberlebt keinen Neustart):
#     nvidia-smi -lgc 1600,3090
# Ohne diesen SM-Taktboden faellt die Karte zwischen zwei Betriebszustaenden hin
# und her (SM 1287 gegen 1525 MHz) und liefert zweigipflige 29 bzw. 38 tok/s bei
# 38 % Streuung - jede Aussage ueber Parametereffekte von wenigen Prozent waere
# dann wertlos. Mit dem Taktboden: Median 39.8 tok/s bei 5 % Streuung.
# Zuruecksetzen mit "nvidia-smi -rgc".
GPU_CLOCK_LOCK = "lgc 1600,3090"


def sh(args, timeout=1800):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def kv(v):
    return {"checked": v is not None, "value": v or "f16"}


def write_cfg(ctx=262144, kcache="q8_0", vcache="q8_0", eval_batch=None,
              phys_batch=None, offload=None, parallel=1, flash=None, threads=None,
              mmap=None, direct_io=None, keep_in_mem=None, kv_gpu=None, auto_fit=None,
              mtp=False, mtp_max=None, mtp_min=None, spec_off=False,
              draft_max=None, draft_min=None, draft_prob=None):
    fields = [
        {"key": "llm.load.contextLength", "value": ctx},
        {"key": "llm.load.numParallelSessions", "value": parallel},
        {"key": "llm.load.llama.kCacheQuantizationType", "value": kv(kcache)},
        {"key": "llm.load.llama.vCacheQuantizationType", "value": kv(vcache)},
    ]

    def add(key, value):
        if value is not None:
            fields.append({"key": key, "value": value})

    add("llm.load.llama.evalBatchSize", eval_batch)
    add("llm.load.llama.physicalBatchSize", phys_batch)
    add("llm.load.llama.acceleration.offloadRatio", offload)
    add("llm.load.llama.flashAttention", None if flash is None else bool(flash))
    add("llm.load.llama.cpuThreadPoolSize", threads)
    add("llm.load.llama.tryMmap", None if mmap is None else bool(mmap))
    add("llm.load.llama.tryDirectIO", None if direct_io is None else bool(direct_io))
    add("llm.load.llama.keepModelInMemory", None if keep_in_mem is None else bool(keep_in_mem))
    add("llm.load.offloadKVCacheToGpu", None if kv_gpu is None else bool(kv_gpu))
    add("llm.load.llama.autoFit", None if auto_fit is None else bool(auto_fit))

    # Achtung: Werden die speculativeDecoding-Keys weggelassen, ist Draft-Decoding
    # NICHT aus, sondern LM Studios Default greift - und der hat es fuer dieses
    # Modell an (nachweisbar an accepted_draft_tokens_count im usage-Block der
    # Antwort). Zum echten Abschalten muss draftMtp explizit auf false gesetzt
    # werden; dafuer ist spec_off da.
    if spec_off:
        fields += [
            {"key": "llm.load.llama.speculativeDecoding.draftMtp", "value": False},
            {"key": "llm.load.llama.speculativeDecoding.draftSimple", "value": False},
        ]
    elif mtp or draft_max is not None:
        fields.append({"key": "llm.load.llama.speculativeDecoding.draftMtp",
                       "value": bool(mtp)})
        fields.append({"key": "llm.load.llama.speculativeDecoding.draftSimple",
                       "value": False})
        # Getrennte Keys: die Mtp-Varianten steuern den MTP-Pfad, die anderen den
        # klassischen Draft-Modell-Pfad. In Runde 1 wurden nur letztere gesetzt.
        add("llm.load.llama.speculativeDecoding.draftMtpMaxTokens", mtp_max)
        add("llm.load.llama.speculativeDecoding.draftMtpMinTokens", mtp_min)
        add("llm.load.llama.speculativeDecoding.draftMaxTokens", draft_max)
        add("llm.load.llama.speculativeDecoding.draftMinTokens", draft_min)
        add("llm.load.llama.speculativeDecoding.draftMinContinueProbability", draft_prob)

    io.open(CFG, "w", encoding="utf-8").write(json.dumps(
        {"preset": "", "operation": {"fields": []}, "load": {"fields": fields}}, indent=2))


def gpu(query):
    rc, out = sh(["nvidia-smi", "--query-gpu=" + query,
                  "--format=csv,noheader,nounits"], 60)
    return out.strip().splitlines()[0] if out.strip() else ""


def vram_mib():
    try:
        return int(gpu("memory.used"))
    except Exception:
        return None


class Sampler(object):
    """Zeichnet Takt und Leistung mit EINEM streamenden nvidia-smi-Prozess auf.

    Die erste Fassung rief nvidia-smi zweimal pro Sekunde als eigenen Prozess auf
    und lief waehrend der gewerteten Laeufe mit. Das kostete rund 20 % tok/s
    (Baseline 30.0 statt 38.2 im Median) und vervierfachte die Streuung. Jetzt
    laeuft genau ein Prozess, und er wird nur um einen separaten Wegwerf-Lauf
    gelegt - die gewerteten Messungen bleiben unbeobachtet.
    """

    FIELDS = ("power.draw,clocks.current.memory,clocks.current.sm,"
              "utilization.gpu,temperature.gpu")

    def __init__(self):
        self.path = os.path.join(os.environ.get("TEMP", "."), "qmax_gpu_trace.csv")
        self.proc = None

    def __enter__(self):
        try:
            self.fh = io.open(self.path, "w", encoding="utf-8")
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=" + self.FIELDS,
                 "--format=csv,noheader,nounits", "--loop-ms=250"],
                stdout=self.fh, stderr=subprocess.DEVNULL)
        except Exception:
            self.proc = None
        return self

    def __exit__(self, *exc):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                pass
        try:
            self.fh.close()
        except Exception:
            pass
        return False

    def summary(self):
        rows = []
        try:
            for line in io.open(self.path, encoding="utf-8"):
                try:
                    rows.append([float(x) for x in line.strip().split(", ")])
                except Exception:
                    pass
        except Exception:
            return {}
        if not rows:
            return {}
        busy = [r for r in rows if r[3] > 30] or rows
        n = len(busy)
        return {
            "power_w_max": round(max(r[0] for r in busy), 1),
            "power_w_avg": round(sum(r[0] for r in busy) / n, 1),
            "memclk_min": int(min(r[1] for r in busy)),
            "memclk_avg": int(sum(r[1] for r in busy) / n),
            "smclk_avg": int(sum(r[2] for r in busy) / n),
            "gpu_util_avg": int(sum(r[3] for r in busy) / n),
            "temp_max": int(max(r[4] for r in busy)),
            "samples": n,
        }


def load(timeout=900):
    sh([LMS, "unload", "--all"], 600)
    time.sleep(2)
    t0 = time.time()
    rc, out = sh([LMS, "load", MODEL_KEY, "--identifier", IDENT, "-y"], timeout)
    ok = "loaded successfully" in out
    return ok, round(time.time() - t0, 1), out[-400:]


SHORT = ("Erklaere in genau fuenf Saetzen, wie ein KV-Cache in einem "
         "Transformer-Modell funktioniert.")


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else round((s[n // 2 - 1] + s[n // 2]) / 2.0, 2)


def measure(runs=10, gen_tokens=256, deep_tokens=11655):
    """Gewertete Laeufe laufen ohne jede Nebenlast.

    Ein Aufwaermlauf faengt Effekte des frisch geladenen Modells ab, danach
    werden 'runs' Laeufe gemessen und der Median gewertet. Die Takterfassung
    haengt bewusst an einem zusaetzlichen, nicht gewerteten Lauf am Ende.
    """
    # Zeitlimits: bei ~38 tok/s dauert ein 256-Token-Lauf rund 7 s. Wer 120 s
    # braucht, ist mehr als 15-fach langsamer und als Konfiguration ohnehin
    # unbrauchbar - etwa f16-KV bei 262k Kontext, wo der Cache den VRAM sprengt
    # und ueber PCIe ausgelagert wird. Ohne Limit haengt der Sweep dort minutenlang.
    res = {}
    try:
        bench.run(IDENT, SHORT, max_tokens=64, temperature=0.0, timeout=90)
    except Exception as e:
        res["warmup_error"] = "%s: %s" % (type(e).__name__, e)
        return res

    gens = []
    for _ in range(runs):
        try:
            r = bench.run(IDENT, SHORT, max_tokens=gen_tokens, temperature=0.0,
                          timeout=120)
        except Exception as e:
            res["run_error"] = "%s: %s" % (type(e).__name__, e)
            break
        if r.get("tok_s"):
            gens.append(r)
    if gens:
        vals = [round(g["tok_s"], 2) for g in gens]
        res["gen_tok_s"] = max(vals)
        res["gen_tok_s_median"] = median(vals)
        res["gen_tok_s_min"] = min(vals)
        res["gen_tok_s_all"] = vals
        best = max(gens, key=lambda x: x["tok_s"])
        res["ttft_s"] = round(best["ttft_s"], 3) if best["ttft_s"] else None

    if deep_tokens and gens:
        p = bench.prompt_of_tokens(deep_tokens)
        try:
            d = bench.run(IDENT, p + "\n\nFasse den Text in einem Satz zusammen.",
                          max_tokens=128, temperature=0.0, timeout=300)
        except Exception as e:
            res["deep_error"] = "%s: %s" % (type(e).__name__, e)
            d = {}
        if d.get("tok_s"):
            res["deep_prompt_tokens"] = d["prompt_tokens"]
            res["deep_gen_tok_s"] = round(d["tok_s"], 2)
            if d["ttft_s"] and d["prompt_tokens"]:
                res["prefill_tok_s"] = round(d["prompt_tokens"] / d["ttft_s"], 1)

    # Separater, nicht gewerteter Lauf nur fuer Takt und Leistungsaufnahme.
    if gens:
        with Sampler() as smp:
            try:
                bench.run(IDENT, SHORT, max_tokens=192, temperature=0.0, timeout=120)
            except Exception:
                pass
            time.sleep(0.5)
        res.update(smp.summary())
    return res


CONFIGS = [
    # --- Referenzen aus Runde 1, zum Anschluss der Messreihen ---
    ("q-baseline-262k-q8",      dict()),
    ("q-r1-best-draft2",        dict(mtp=True, draft_max=2, draft_min=0, draft_prob=0.75)),

    # --- MTP ueber die dedizierten Keys: der eigentliche Testgegenstand ---
    ("q-mtp-max1",              dict(mtp=True, mtp_max=1)),
    ("q-mtp-max2",              dict(mtp=True, mtp_max=2)),
    ("q-mtp-max3",              dict(mtp=True, mtp_max=3)),
    ("q-mtp-max4",              dict(mtp=True, mtp_max=4)),
    ("q-mtp-max6",              dict(mtp=True, mtp_max=6)),
    ("q-mtp-max2-min1",         dict(mtp=True, mtp_max=2, mtp_min=1)),
    ("q-mtp-max3-min2",         dict(mtp=True, mtp_max=3, mtp_min=2)),
    # Beide Key-Familien gleichzeitig, falls LM Studio sie kombiniert auswertet
    ("q-mtp-max2-plus-draft2",  dict(mtp=True, mtp_max=2, draft_max=2, draft_prob=0.75)),

    # --- KV-Cache: in Runde 1 fest auf q8_0, jetzt frei ---
    ("q-kv-f16-262k",           dict(kcache=None, vcache=None)),
    ("q-kv-f16-32k",            dict(ctx=32768, kcache=None, vcache=None)),
    ("q-kv-q4-262k",            dict(kcache="q4_0", vcache="q4_0")),

    # --- Kontext als freie Variable ---
    ("q-ctx4k",                 dict(ctx=4096)),
    ("q-ctx16k",                dict(ctx=16384)),
    ("q-ctx131k",               dict(ctx=131072)),

    # --- In Runde 1 gar nicht angefasst ---
    ("q-physbatch-512",         dict(phys_batch=512)),
    ("q-physbatch-2048",        dict(phys_batch=2048)),
    ("q-threads8",              dict(threads=8)),
    ("q-threads16",             dict(threads=16)),
    ("q-kvgpu-on",              dict(kv_gpu=True)),
    ("q-directio",              dict(direct_io=True)),
    ("q-autofit-off",           dict(auto_fit=False, offload=1)),

    # --- Streuung ---
    ("q-baseline-wdh",          dict()),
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
        rec = {"config": name, "model": MODEL_KEY, "params": kwargs,
               "loaded": ok, "load_s": secs}
        if not ok:
            rec["error"] = tail.strip()[-260:]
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
