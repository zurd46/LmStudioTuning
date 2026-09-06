# -*- coding: utf-8 -*-
"""Sweep fuer glm-4.7-flash (glm4_moe_lite, 30B-A3B MoE, 22,9 GiB Q6_K).

Die Ausgangslage ist das GEGENTEIL der Flash-Next-Runde: Dort passten 120 GB
nicht ins VRAM, und der einzige wirksame Hebel war die Frage, WAS auf der CPU
bleibt. Hier passen 22,9 GiB Gewichte vollstaendig in die 32,6 GB der Karte.
numCpuExpertLayersRatio ist damit kein Hebel mehr, sondern ein Fehler - jeder
Expertenblock auf der CPU kostet nur.

Architektur (config.json von zai-org/GLM-4.7-Flash):

  * 47 Bloecke, hidden 2048, first_k_dense_replace = 1 (Block 0 ist dicht)
  * 64 Experten, davon 4 aktiv, moe_intermediate_size 1536, dazu 1 Shared Expert
  * MLA-Attention: q_lora_rank 768, kv_lora_rank 512, qk_nope 192, qk_rope 64,
    v_head_dim 256, 20 Heads. Der KV-Cache ist dadurch pro Token winzig
    (512 + 64 = 576 Werte je Block statt 20 * 256).
  * max_position_embeddings 202752
  * num_nextn_predict_layers = 1  ->  das Basismodell HAT einen MTP-Head.

Der letzte Punkt ist der wichtigste. In TUNING-FLASH-NEXT.md scheiterte MTP
daran, dass das GGUF gar keinen Head enthielt und der Draft-Resolver externe
Heads nicht aufloest. Hier ist der Head Teil des Modells; ob die Konvertierung
(llama.cpp b7779) ihn uebernommen hat, entscheidet sich an den nextn-Tensoren
im GGUF - siehe check_gguf.py. Ist er da, ist draftMtp der groesste erwartbare
Hebel (1,3-2x), und zwar ohne Qualitaetsverlust: MTP ist exaktes spekulatives
Decoding, verworfene Tokens aendern die Ausgabe nicht.

Erwartete Bandbreitenrechnung: aktiv sind rund 3 B Parameter, in Q6_K also
~2,4 GiB je Token. Bei den ~700 GB/s effektiver GDDR7-Bandbreite der Karte
waeren das theoretisch ~290 tok/s; realistisch ist ein Bruchteil davon.
"""
import io, json, os, subprocess, sys, time
import bench

LMS = r"C:\Users\zurdw119\.cache\lm-studio\bin\lms.exe"
CFGROOT = (r"C:\Users\zurdw119\.cache\lm-studio\.internal"
           r"\user-concrete-model-default-config")

# Ueber Umgebungsvariablen umschaltbar, damit dieselbe Mechanik die zweite
# Quantisierung vermessen kann, ohne dass eine Kopie des Skripts entsteht.
# Wichtig dabei: die Q4-Datei liegt bewusst in einem EIGENEN Repo-Ordner. Lagen
# beide Quants im selben Ordner, wuerde der Modellschluessel mehrdeutig ("2
# models match the provided model key") und `lms load` koennte die falsche
# Variante erwischen - die Falle aus TUNING-FLASH-NEXT.md, Abschnitt 8.
CFG = os.environ.get("GLM_CFG", os.path.join(
    CFGROOT, "lmstudio-community", "GLM-4.7-Flash-GGUF",
    "GLM-4.7-Flash-Q6_K.gguf.json"))
MODEL_KEY = os.environ.get("GLM_KEY", "glm-4.7-flash")
IDENT = "glmbench"
OUT = os.environ.get("GLM_OUT", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results-glm.jsonl"))

# 22,9 GiB von der NVMe sind in Sekunden gelesen - anders als die 120 GB der
# Flash-Next-Runde. Ein knappes Limit deckt Haenger schnell auf.
LOAD_TIMEOUT = 420


def sh(args, timeout=1800):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def kv(v):
    return {"checked": v is not None, "value": v or "f16"}


def write_cfg(ctx=None, kcache="q8_0", vcache="q8_0", eval_batch=None,
              phys_batch=None, offload=1.0, parallel=1, flash=None, threads=None,
              mmap=None, keep_in_mem=None, kv_gpu=None, auto_fit=False,
              n_cpu_moe=None, num_experts=None, unified_kv=None,
              ctx_checkpoints=None, mtp=None, simple=None, draft_max=None,
              draft_min=None, draft_p=None, split=None, fp16_kv=None):
    """Schreibt die Ladekonfiguration.

    Schluessel aus dem Schema im App-Bundle (resources/, grep nach 'llm.load.').
    Die Hilfe von `lms load` kennt nur einen Bruchteil davon - die Lehre aus
    TUNING-FLASH-NEXT.md, Abschnitt 10.

    Voreinstellung hier: offload=1.0 und auto_fit=False in JEDER Konfiguration.
    Das Modell passt ins VRAM; alles andere waere ein kuenstliches Handicap.
    autoFit muss aus, sonst ueberschreibt LM Studio die Aufteilung.
    """
    fields = [
        {"key": "llm.load.numParallelSessions", "value": parallel},
        {"key": "llm.load.llama.kCacheQuantizationType", "value": kv(kcache)},
        {"key": "llm.load.llama.vCacheQuantizationType", "value": kv(vcache)},
    ]

    def add(key, value):
        if value is not None:
            fields.append({"key": key, "value": value})

    add("llm.load.contextLength", ctx)
    add("llm.load.llama.evalBatchSize", eval_batch)
    add("llm.load.llama.physicalBatchSize", phys_batch)
    add("llm.load.llama.acceleration.offloadRatio", offload)
    add("llm.load.llama.flashAttention", None if flash is None else bool(flash))
    add("llm.load.llama.cpuThreadPoolSize", threads)
    add("llm.load.llama.tryMmap", None if mmap is None else bool(mmap))
    add("llm.load.llama.keepModelInMemory",
        None if keep_in_mem is None else bool(keep_in_mem))
    add("llm.load.offloadKVCacheToGpu", None if kv_gpu is None else bool(kv_gpu))
    add("llm.load.llama.autoFit", None if auto_fit is None else bool(auto_fit))
    add("llm.load.numCpuExpertLayersRatio", n_cpu_moe)
    add("llm.load.numExperts", num_experts)
    add("llm.load.useUnifiedKvCache", None if unified_kv is None else bool(unified_kv))
    add("llm.load.llama.contextCheckpoints", ctx_checkpoints)
    add("llm.load.llama.useFp16ForKVCache", None if fp16_kv is None else bool(fp16_kv))
    add("llm.load.splitStrategy", split)
    # Spekulatives Decoding. draftMtp braucht den modelleigenen MTP-Head,
    # draftSimple kommt ohne Draft-Modell aus (Prompt-Lookup: es raet die
    # Fortsetzung aus bereits gesehenem Text und ist deshalb vor allem bei
    # wiederholenden Ausgaben wie Code stark).
    add("llm.load.llama.speculativeDecoding.draftMtp",
        None if mtp is None else bool(mtp))
    add("llm.load.llama.speculativeDecoding.draftSimple",
        None if simple is None else bool(simple))
    add("llm.load.llama.speculativeDecoding.draftMaxTokens", draft_max)
    add("llm.load.llama.speculativeDecoding.draftMinTokens", draft_min)
    add("llm.load.llama.speculativeDecoding.draftMinContinueProbability", draft_p)

    d = os.path.dirname(CFG)
    if not os.path.isdir(d):
        os.makedirs(d)
    io.open(CFG, "w", encoding="utf-8").write(json.dumps(
        {"preset": "", "operation": {"fields": []}, "load": {"fields": fields}},
        indent=2))


def gpu(query):
    rc, out = sh(["nvidia-smi", "--query-gpu=" + query,
                  "--format=csv,noheader,nounits"], 60)
    return out.strip().splitlines()[0] if out.strip() else ""


def vram_mib():
    try:
        return int(gpu("memory.used"))
    except Exception:
        return None


def free_ram_gb():
    rc, out = sh(["powershell", "-NoProfile", "-Command",
                  "[math]::Round((Get-CimInstance Win32_OperatingSystem)"
                  ".FreePhysicalMemory/1MB,2)"], 60)
    try:
        return float(out.strip().splitlines()[-1])
    except Exception:
        return None


class Sampler(object):
    """Ein einziger streamender nvidia-smi-Prozess, nur um UNGEWERTETE Laeufe.

    Grund siehe TUNING-QWEN-MAX.md Abschnitt 6: eine Fassung, die nvidia-smi
    zweimal pro Sekunde als eigenen Prozess waehrend der gewerteten Laeufe rief,
    drueckte den Median um 20 %.
    """

    FIELDS = ("power.draw,clocks.current.memory,clocks.current.sm,"
              "utilization.gpu,temperature.gpu")

    def __init__(self):
        self.path = os.path.join(os.environ.get("TEMP", "."), "glm_gpu_trace.csv")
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
        # Anders als bei Flash-Next liegt hier alles auf der GPU; sie sollte
        # durchgehend beschaeftigt sein. Die 30-%-Schwelle des 27B-Sweeps passt.
        busy = [r for r in rows if r[3] > 30] or rows
        n = len(busy)
        return {
            "power_w_max": round(max(r[0] for r in busy), 1),
            "power_w_avg": round(sum(r[0] for r in busy) / n, 1),
            "memclk_min": int(min(r[1] for r in busy)),
            "memclk_avg": int(sum(r[1] for r in busy) / n),
            "smclk_avg": int(sum(r[2] for r in busy) / n),
            "gpu_util_avg": int(sum(r[3] for r in busy) / n),
            "gpu_util_max": int(max(r[3] for r in busy)),
            "temp_max": int(max(r[4] for r in busy)),
            "samples": n,
        }


def loaded_ctx():
    """Fragt ab, welchen Kontext LM Studio TATSAECHLICH geladen hat.

    Hinzugefuegt, nachdem zwei Laeufe mit identischer Konfiguration 30 410 und
    31 760 MiB belegten (126,6 gegen 23,9 tok/s). Die angeforderte
    Kontextlaenge steht in der Konfiguration, die geladene nur hier - und ohne
    diese Unterscheidung laesst sich der Widerspruch nicht aufloesen.
    """
    try:
        for m in bench.loaded():
            return m.get("loaded_context_length")
    except Exception:
        pass
    return None


def load(timeout=LOAD_TIMEOUT):
    sh([LMS, "unload", "--all"], 600)
    time.sleep(3)
    t0 = time.time()
    rc, out = sh([LMS, "load", MODEL_KEY, "--identifier", IDENT, "-y"], timeout)
    ok = "loaded successfully" in out
    return ok, round(time.time() - t0, 1), out[-600:]


SHORT = ("Erklaere in genau fuenf Saetzen, wie ein KV-Cache in einem "
         "Transformer-Modell funktioniert.")


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else round((s[n // 2 - 1] + s[n // 2]) / 2.0, 2)


def measure(runs=6, gen_tokens=512, deep_tokens=8000):
    """Ein Aufwaermlauf, dann 'runs' gewertete Laeufe ohne jede Nebenlast.

    gen_tokens ist mit 512 deutlich hoeher als die 128 der Flash-Next-Runde.
    Grund: Bei erwarteten 80-150 tok/s waere ein 128-Token-Lauf nach gut einer
    Sekunde vorbei, und die Anlaufkosten des ersten Tokens wuerden das Ergebnis
    dominieren. Bei spekulativem Decoding kommt hinzu, dass sich die Trefferrate
    des Draft-Heads erst ueber einige hundert Tokens einpendelt.
    """
    try:
        bench.run(IDENT, SHORT, max_tokens=64, timeout=300)
    except Exception as e:
        return {"error": "warmup: %s" % e}

    vals, ttfts = [], []
    for _ in range(runs):
        try:
            r = bench.run(IDENT, SHORT, max_tokens=gen_tokens, timeout=240)
        except Exception as e:
            return {"error": "run: %s" % e, "gen_tok_s_all": vals}
        if r.get("tok_s"):
            vals.append(round(r["tok_s"], 2))
            ttfts.append(r.get("ttft_s"))
    if not vals:
        return {"error": "keine Messwerte"}

    res = {
        "gen_tok_s": max(vals),
        "gen_tok_s_median": median(vals),
        "gen_tok_s_min": min(vals),
        "gen_tok_s_all": vals,
        "ttft_s": round(sum(t for t in ttfts if t) /
                        max(1, len([t for t in ttfts if t])), 3),
    }

    # Langkontext-Lauf. Bei MLA-Attention ist der KV-Cache klein, der Abfall
    # ueber den Kontext sollte also geringer ausfallen als bei GQA-Modellen -
    # das ist eine pruefbare Vorhersage, keine Annahme.
    try:
        deep = bench.run(IDENT, bench.prompt_of_tokens(deep_tokens) +
                         "\n\nFasse den obigen Text in drei Saetzen zusammen.",
                         max_tokens=128, timeout=600)
        res["deep_prompt_tokens"] = deep.get("prompt_tokens")
        res["deep_gen_tok_s"] = round(deep["tok_s"], 2) if deep.get("tok_s") else None
        if deep.get("ttft_s") and deep.get("prompt_tokens"):
            res["prefill_tok_s"] = round(deep["prompt_tokens"] / deep["ttft_s"], 1)
    except Exception:
        pass
    return res


def run_one(name, params):
    print("\n=== %s ===" % name, flush=True)
    write_cfg(**params)
    ok, load_s, tail = load()
    rec = {"config": name, "params": params, "load_ok": ok, "load_s": load_s,
           "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not ok:
        rec["error"] = tail
        print("  LADEN FEHLGESCHLAGEN: %s" % tail[-300:], flush=True)
    else:
        rec["vram_mib"] = vram_mib()
        rec["loaded_ctx"] = loaded_ctx()
        rec["free_ram_gb"] = free_ram_gb()
        # Takterfassung nur um einen separaten, NICHT gewerteten Lauf.
        with Sampler() as s:
            try:
                bench.run(IDENT, SHORT, max_tokens=256, timeout=300)
            except Exception:
                pass
            time.sleep(1)
        rec["gpu"] = s.summary()
        rec.update(measure())
        print("  VRAM %s MiB  load %.0fs  %s" % (
            rec.get("vram_mib"), load_s,
            rec.get("gen_tok_s_all") or rec.get("error")), flush=True)
    with io.open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ---------------------------------------------------------------------------
# Runde 1: Die Kontextachse - und die Frage, ob die VRAM-Klippe wieder zuschlaegt.
#
# Erste Messung im Auslieferungszustand (autoFit, ohne jede Vorgabe):
#
#     24,6 tok/s   bei   31 511 MiB VRAM   und 202 752 Token Kontext
#
# Beides zusammen ist der Verdacht dieser Runde. 24,6 tok/s sind fuer ein
# Modell mit ~3 B aktiven Parametern, das VOLLSTAENDIG im VRAM liegt, viel zu
# wenig - qwen3.8-27b-q4km liefert auf derselben Karte 40 tok/s mit dem
# Siebenfachen an aktiven Gewichten. Und 31 511 MiB liegen genau an der Klippe,
# die in TUNING-FLASH-NEXT.md fuenfmal unabhaengig bei rund 32,1 von 32,6 GB
# getroffen wurde.
#
# Die Rechnung dazu: 22,9 GiB Gewichte = 23 474 MiB. Der Rest, gut 8 GB, ist
# KV-Cache und Compute-Buffer fuer den vollen Kontext. Bei MLA speichert
# llama.cpp je Block und Token nur den komprimierten Latent (kv_lora_rank 512 +
# qk_rope 64 = 576 Werte, siehe deepseek2.attention.key_length im GGUF):
#
#     47 Bloecke * 576 Werte * 1 Byte (q8_0) = 27 KiB je Token
#     202 752 Token  ->  5,3 GiB     32 768 Token  ->  0,9 GiB
#
# Kuerzerer Kontext gibt hier also 4,4 GiB frei - und zwar genau dort, wo die
# Klippe steht. Deshalb faehrt diese Runde die Kontextachse von 202k bis 8k ab,
# bevor irgendein anderer Parameter angefasst wird. Erst wenn klar ist, wo das
# VRAM unter der Klippe liegt, sind die uebrigen Achsen ueberhaupt lesbar.
#
# MTP ist bereits ausgeschlossen: check_gguf.py findet in den 844 Tensoren
# keinen nextn-Head - die Konvertierung nach der deepseek2-Architektur hat ihn
# fallen lassen. Ein Lauf bleibt trotzdem drin, um den Befund zu belegen statt
# ihn nur zu behaupten. Als spekulative Option bleibt draftSimple, das ohne
# Draft-Modell auskommt.
# ---------------------------------------------------------------------------
CONFIGS = [
    ("g-baseline",     dict(auto_fit=True, offload=None, kcache=None, vcache=None)),
    # Kontextachse, alles andere gleich (voller Offload, KV q8_0).
    ("g-ctxmax",       dict(ctx=202752)),
    ("g-ctx131k",      dict(ctx=131072)),
    ("g-ctx65k",       dict(ctx=65536)),
    ("g-ctx32k",       dict(ctx=32768)),
    ("g-ctx8k",        dict(ctx=8192)),
    # KV-Genauigkeit auf mittlerem Kontext.
    ("g-ctx32k-kvf16", dict(ctx=32768, kcache=None, vcache=None)),
    ("g-ctx32k-kvq4",  dict(ctx=32768, kcache="q4_0", vcache="q4_0")),
    # Flash Attention explizit - bei MLA nicht selbstverstaendlich.
    ("g-ctx32k-flash-on",  dict(ctx=32768, flash=True)),
    ("g-ctx32k-flash-off", dict(ctx=32768, flash=False)),
    # Spekulatives Decoding: der Beleg fuer den fehlenden MTP-Head, und die
    # Alternative, die ohne Draft-Modell auskommt.
    ("g-ctx32k-mtp",    dict(ctx=32768, mtp=True)),
    ("g-ctx32k-simple", dict(ctx=32768, simple=True)),

    # -----------------------------------------------------------------------
    # Runde 2.
    #
    # Runde 1 hat drei Dinge geklaert und eines offen gelassen.
    #
    # Geklaert: (a) Die Kontextachse ist flach - 8k bis 202k liegen zwischen
    # 126,3 und 128,3 tok/s. Der volle Kontext kostet nichts, was bei MLA auch
    # zu erwarten war. (b) Ein quantisierter KV-Cache kostet rund 3,5 %, und
    # zwar unabhaengig von der Bit-Tiefe: f16 131,3 gegen q4_0 127,4 und q8_0
    # 126,8. Nicht die Groesse des Caches kostet, sondern das Dequantisieren
    # bei jedem Attention-Schritt. Das ist die Umkehrung der Flash-Next-Runde,
    # wo q8_0 kostenlos war - dort war VRAM knapp und der gesparte Platz mehr
    # wert als der Aufschlag. (c) Spekulatives Decoding faellt komplett aus:
    # draftMtp findet keinen Head im GGUF, draftSimple verlangt ein
    # Draft-Modell, und ein vokabularkompatibles kleineres Geschwistermodell
    # existiert nicht.
    #
    # Offen: Der GESAMTE Abstand zwischen bester und schlechtester
    # Konfiguration betraegt 4 %. Ohne Rauschboden ist davon keine einzige
    # Aussage belastbar - genau der Fehler, an dem in TUNING-FLASH-NEXT.md
    # Runde 5 die Threadzahl-Aussage gescheitert ist. Deshalb stehen hier drei
    # Wiederholungen derselben Konfiguration ueber GETRENNTE Ladevorgaenge am
    # Anfang, bevor irgendein neuer Parameter gewertet wird.
    #
    # Danach die Achsen, die Runde 1 nicht erreicht hat, alle auf f16-KV:
    # Flash Attention (in Runde 1 nur mit quantisiertem V-Cache pruefbar, und
    # dort erzwungen), Batch-Groessen, Threads und die Speicherpfade.
    # -----------------------------------------------------------------------
    ("g2-noise-a", dict(ctx=32768, kcache=None, vcache=None)),
    ("g2-noise-b", dict(ctx=32768, kcache=None, vcache=None)),
    ("g2-noise-c", dict(ctx=32768, kcache=None, vcache=None)),
    # Kontext bei f16 - der beste Wert aus Runde 1 stand auf 32k, die Baseline
    # mit vollem Kontext lag 1,5 % darunter. Ob das der Kontext war oder das
    # Rauschen, entscheidet sich hier.
    ("g2-f16-ctxmax",  dict(ctx=202752, kcache=None, vcache=None)),
    ("g2-f16-ctx131k", dict(ctx=131072, kcache=None, vcache=None)),
    # Flash Attention, jetzt beidseitig pruefbar.
    ("g2-f16-flash-on",  dict(ctx=32768, kcache=None, vcache=None, flash=True)),
    ("g2-f16-flash-off", dict(ctx=32768, kcache=None, vcache=None, flash=False)),
    # Batch-Groessen. Erwartung: wirkt auf den Prefill, nicht auf die
    # Generierung - das Modell verarbeitet beim Dekodieren ein Token je Schritt.
    ("g2-f16-evalbatch1024", dict(ctx=32768, kcache=None, vcache=None,
                                  eval_batch=1024)),
    ("g2-f16-physbatch1024", dict(ctx=32768, kcache=None, vcache=None,
                                  phys_batch=1024)),
    # Threads: sollte wirkungslos sein, weil keine Schicht auf der CPU liegt.
    # Eine wirkungslose Achse ist trotzdem ein Ergebnis, wenn sie gemessen ist.
    ("g2-f16-threads8", dict(ctx=32768, kcache=None, vcache=None, threads=8)),
    # Speicherpfade.
    ("g2-f16-unifiedkv-off", dict(ctx=32768, kcache=None, vcache=None,
                                  unified_kv=False)),
    ("g2-f16-mmap-off",      dict(ctx=32768, kcache=None, vcache=None, mmap=False)),
    ("g2-f16-keepinmem",     dict(ctx=32768, kcache=None, vcache=None,
                                  keep_in_mem=True)),

    # -----------------------------------------------------------------------
    # Runde 3: die Klippe einkreisen.
    #
    # Rauschboden aus den drei Wiederholungen von Runde 2: 129,96 / 130,50 /
    # 131,34 tok/s, also 1,1 % Spanne. Damit ist entscheidbar, was ein Effekt
    # ist und was nicht:
    #
    #   Klippe (202k, f16, 31 655 MiB)   129 -> 25,6   -80 %   eindeutig
    #   Flash Attention aus              130 -> 113    -12 %   eindeutig
    #                bei 8k Kontext      114 ->  47    -58 %   eindeutig
    #   KV quantisiert                   130 -> 127     -3 %   knapp darueber
    #   alles Uebrige                    129,3 - 130,8          im Rauschen
    #
    # Die Klippe ist die einzige Achse, auf der noch etwas zu holen ist - und
    # sie ist erschreckend scharf. 131 072 Token belegen 31 337 MiB und laufen
    # mit 129,2; 202 752 Token belegen 31 655 MiB und brechen auf 25,6 ein.
    # 318 MiB entscheiden ueber den Faktor fuenf.
    #
    # Diese Runde beantwortet zwei Fragen. Erstens: wo genau liegt die Kante?
    # Zwischen 131k und 202k wird halbiert. Zweitens - und praktisch wichtiger:
    # wie viel Reserve braucht eine Empfehlung? 131k liegt nur 318 MiB unter
    # der Kante, und schon ein zweiter Prozess auf der Karte kippt sie darueber.
    # Genau diese Warnung steht in TUNING-FLASH-NEXT.md, Abschnitt 4.
    #
    # Der Wiederholungslauf auf 202k ist kein Luxus: Ein Einbruch um 80 % aus
    # einer einzigen Konfiguration heraus gehoert bestaetigt, bevor er in eine
    # Empfehlung eingeht.
    # -----------------------------------------------------------------------
    ("g3-f16-ctxmax-wdh", dict(ctx=202752, kcache=None, vcache=None)),
    ("g3-f16-ctx180k",    dict(ctx=184320, kcache=None, vcache=None)),
    ("g3-f16-ctx160k",    dict(ctx=163840, kcache=None, vcache=None)),
    ("g3-f16-ctx147k",    dict(ctx=147456, kcache=None, vcache=None)),
    ("g3-f16-ctx98k",     dict(ctx=98304,  kcache=None, vcache=None)),
    # Der Gegenkandidat fuer alle, die den vollen Kontext brauchen: mit q8_0
    # passen 202k unter die Kante (30 410 MiB in Runde 1). Wiederholung, weil
    # dieser Wert sonst als einzelne Messung in die Empfehlung ginge.
    ("g3-q8-ctxmax-wdh",  dict(ctx=202752, kcache="q8_0", vcache="q8_0")),

    # -----------------------------------------------------------------------
    # Runde 4: der volle Kontext, und ein unerwarteter VRAM-Fresser.
    #
    # Auftrag: die schnellste Konfiguration MIT vollem Kontext (202 752) als
    # Standard setzen. Mit f16-Cache ist das ausgeschlossen - der liegt bei
    # 31 655 bis 31 825 MiB und damit ueber der Klippe (25 tok/s, dreimal
    # reproduziert). Bleibt der quantisierte Cache, der in Runde 1 mit q8_0
    # 30 410 MiB belegte und 126,6 tok/s lieferte.
    #
    # Beim Setzen dieser Konfiguration trat jedoch etwas Unerwartetes auf:
    # dieselben Parameter, aber mit `flashAttention: true` EXPLIZIT gesetzt
    # statt weggelassen, belegten 31 743 MiB und fielen auf 24,1 tok/s. Der
    # Leerlauf der Karte lag dabei bei 682 MiB, also niedriger als in Runde 1 -
    # Fremdprozesse scheiden als Erklaerung aus.
    #
    # Das ist doppelt ueberraschend. Erstens, weil Flash Attention Speicher
    # sparen sollte, nicht kosten. Zweitens, weil bei 32 768 Token beide
    # Varianten exakt dasselbe VRAM belegten (25 392 MiB in Runde 1, gesetzt
    # wie ungesetzt) - der Effekt taucht also erst am oberen Ende der
    # Kontextskala auf.
    #
    # Ein Verdacht aus einer einzelnen Messung ist keine Grundlage fuer eine
    # Standardkonfiguration. Deshalb hier alle vier Kombinationen aus
    # KV-Quantisierung und Flash-Attention-Schalter bei vollem Kontext, direkt
    # hintereinander und unter identischen Bedingungen. Die q4_0-Varianten
    # laufen mit, weil sie rund 2,6 GB weniger KV-Cache brauchen und damit die
    # Reserve zur Klippe deutlich vergroessern - bei einer Geschwindigkeit, die
    # in Runde 1 von q8_0 nicht unterscheidbar war (127,4 gegen 126,8).
    # -----------------------------------------------------------------------
    ("g4-ctxmax-q8-flashunset", dict(ctx=202752, kcache="q8_0", vcache="q8_0")),
    ("g4-ctxmax-q8-flashon",    dict(ctx=202752, kcache="q8_0", vcache="q8_0",
                                     flash=True)),
    ("g4-ctxmax-q4-flashunset", dict(ctx=202752, kcache="q4_0", vcache="q4_0")),
    ("g4-ctxmax-q4-flashon",    dict(ctx=202752, kcache="q4_0", vcache="q4_0",
                                     flash=True)),

    # -----------------------------------------------------------------------
    # Runde 5: Q4_K_M - der volle Kontext ohne den Faktor 5.
    #
    # Auf Q6_K ist voller Kontext erledigt. Alle vier Kombinationen aus
    # KV-Quantisierung und Flash-Schalter belegten 31 760 bis 31 788 MiB und
    # lieferten 23,9 bis 25,0 tok/s. Bemerkenswert daran: Das VRAM war in allen
    # vier Faellen praktisch gleich, obwohl q4_0 rechnerisch 2,6 GB weniger
    # Cache braucht als q8_0. Bei 32 768 Token unterschieden sich dieselben
    # Varianten noch sauber (26 141 / 25 392 / 24 968 MiB, in guter
    # Uebereinstimmung mit 47 Bloecken * 576 Werten * Kontext). Am oberen Ende
    # konvergiert alles auf denselben Wert - die Karte laeuft in denselben
    # Ueberlaufzustand, egal wie klein der Cache angefordert wird.
    #
    # Die Rechnung sagt, woran es liegt, und sie sagt auch, was hilft:
    #
    #   Q6_K  23 474 MiB Gewichte + 5 829 (q8_0 bei 202k) + Buffer  ->  ueber
    #   Q4_K_M 17 292 MiB Gewichte + 5 829                  + Buffer ->  darunter
    #   Q4_K_M 17 292 MiB Gewichte + 10 973 (f16 bei 202k)  + Buffer ->  knapp
    #
    # Q4_K_M spart 6,2 GB an Gewichten - genau die Groessenordnung, die bei
    # Q6_K fehlt. Damit ist voller Kontext moeglich, und zwar voraussichtlich
    # sogar mit dem f16-Cache, der sich in Runde 1 als der schnellste erwiesen
    # hat. Die Reihenfolge f16 > quantisiert bleibt zu pruefen, weil sie dort
    # bei kurzem Kontext gemessen wurde.
    #
    # Aufruf mit eigenem Schluessel, eigener Konfigurationsdatei und eigener
    # Ergebnisdatei:
    #   GLM_KEY=glm-4.7-flash-q4km GLM_CFG=... GLM_OUT=results-glm-q4.jsonl
    # -----------------------------------------------------------------------
    ("q4m-ctxmax-f16",  dict(ctx=202752, kcache=None, vcache=None)),
    ("q4m-ctxmax-q8",   dict(ctx=202752, kcache="q8_0", vcache="q8_0")),
    ("q4m-ctx131k-f16", dict(ctx=131072, kcache=None, vcache=None)),
    ("q4m-ctx32k-f16",  dict(ctx=32768,  kcache=None, vcache=None)),

    # -----------------------------------------------------------------------
    # Runde 6: eine brauchbare Q6_K-Konfiguration mit Reserve.
    #
    # Q6_K bleibt als Qualitaetsvariante installiert und braucht deshalb eine
    # Einstellung, die nicht an der Klippe steht. Gemessen sind bisher nur die
    # Extreme: 32k mit f16 bei 26 141 MiB (131,26 tok/s, 5,4 GB Reserve) und
    # 131k mit f16 bei 31 337 MiB (129,18 tok/s, aber nur ~160 MiB Reserve -
    # als Standard unbrauchbar, weil jeder zweite GPU-Prozess sie kippt).
    #
    # Dazwischen fehlen Messpunkte. 65k und 98k schliessen die Luecke.
    # -----------------------------------------------------------------------
    ("g6-ctx98k-f16", dict(ctx=98304, kcache=None, vcache=None, flash=True)),
    ("g6-ctx65k-f16", dict(ctx=65536, kcache=None, vcache=None, flash=True)),
]


def main():
    only = sys.argv[1:]
    todo = [(n, p) for n, p in CONFIGS if not only or any(o in n for o in only)]
    if not todo:
        sys.exit("Keine passende Konfiguration. Verfuegbar:\n  " +
                 "\n  ".join(n for n, _ in CONFIGS))
    print("%d Konfigurationen" % len(todo), flush=True)
    for n, p in todo:
        try:
            run_one(n, p)
        except Exception as e:
            print("  ABBRUCH %s: %s" % (n, e), flush=True)
    sh([LMS, "unload", "--all"], 600)


if __name__ == "__main__":
    main()
