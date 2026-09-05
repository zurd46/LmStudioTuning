# -*- coding: utf-8 -*-
"""Sweep fuer qwen3.8-flash-next (qwen4exp, 512x56B MoE, 120 GB Q4_K_M).

Ausgangslage unterscheidet sich von allen bisherigen Runden:

  * Das Modell ist mit 120 GB groesser als der Hauptspeicher allein (128 GB) es
    bequem fasst. Gemessen wurde trotzdem: waehrend 30 s Generierung null Lese-
    zugriffe auf die Modellplatte (Win32_PerfRawData_PerfDisk_LogicalDisk,
    DiskReadBytesPerSec unveraendert). Das Modell ist vollstaendig resident,
    verteilt auf ~115 GB RAM und ~20 GB VRAM. Paging ist also NICHT die Bremse.
  * Damit liegen 12,8 GB VRAM brach (19,8 von 32,6 GB belegt). Ob mehr GPU-
    Offload hilft, ist die zentrale offene Frage - bei DeepSeek war Teil-Offload
    um Faktor 5 schaedlich, aber das war eine andere Architektur.
  * Die Architektur hat einen erheblichen dichten Anteil, der bei JEDEM Token
    gelesen wird: 48 Bloecke, davon nur jeder 4. volle Attention
    (full_attention_interval=4), der Rest SSM; dazu Shared Experts, Hyper-
    Connections, PLE und ein 248320-Token-Vokabular. Genau dieser Anteil gehoert
    auf die GPU, waehrend die 512 spaerlichen Experten im RAM bleiben.
  * Kein MTP-Head im GGUF (keine nextn-/mtp-Tensoren in allen drei Shards),
    kein passendes Draft-Modell - spekulatives Decoding faellt hier aus.

Treiberseitige Vorbedingung, wie in TUNING-QWEN-MAX.md:

    nvidia-smi -lgc 1600,3090
    nvidia-smi -lmc 14001

Ohne sie steht die Karte mitten in der Inferenz auf pstate P8 - Speichertakt
810 statt 14001 MHz, 30 W von 200 W - und die Streuung zweier identischer Laeufe
liegt bei 18,8 %. Das ist groesser als fast jeder gesuchte Effekt; ein Sweep
waere unter diesen Bedingungen nach eurer eigenen Methodik wertlos.

Anders als beim 27B wird hier zusaetzlich der SPEICHERtakt festgenagelt. In
Runde Qwen-Max war -lmc 14001 schaedlich, weil es die Karte im langsamen
SM-State fixierte; dort lag der Speichertakt aber ohnehin schon bei ~13 300.
Hier steht er bei 810 - der Ausgangszustand ist ein voellig anderer.
"""
import io, json, os, subprocess, sys, time
import bench

LMS = r"C:\Users\zurdw119\.cache\lm-studio\bin\lms.exe"
CFG = (r"C:\Users\zurdw119\.cache\lm-studio\.internal\user-concrete-model-default-config"
       r"\lmstudio-community\Qwen3.8-Flash-Next-GGUF"
       r"\Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf.json")
MODEL_KEY = "qwen3.8-flash-next"
IDENT = "fnbench"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results-flash-next.jsonl")

# Ladezeiten sind hier der teuerste Posten: 120 GB muessen bei jedem Konfig-
# wechsel neu eingelesen werden. Deshalb grosszuegiges Limit.
LOAD_TIMEOUT = 1500


def sh(args, timeout=1800):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def kv(v):
    return {"checked": v is not None, "value": v or "f16"}


def write_cfg(ctx=None, kcache="q8_0", vcache="q8_0", eval_batch=None,
              phys_batch=None, offload=None, parallel=1, flash=None, threads=None,
              mmap=None, direct_io=None, keep_in_mem=None, kv_gpu=None, auto_fit=None,
              n_cpu_moe=None, num_experts=None, unified_kv=None, ctx_checkpoints=None):
    """Schreibt die Ladekonfiguration.

    Die Schluessel stammen aus dem Schema in LM Studios App-Bundle
    (resources/, grep nach 'llm.load.'). Die CLI-Hilfe von `lms load` kennt nur
    einen Bruchteil davon - insbesondere die beiden wichtigsten fehlen dort:

      llm.load.numCpuExpertLayersRatio  ("force MoE experts onto CPU")
      llm.load.numExperts               ("Anzahl der Experten")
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
    add("llm.load.llama.tryDirectIO", None if direct_io is None else bool(direct_io))
    add("llm.load.llama.keepModelInMemory", None if keep_in_mem is None else bool(keep_in_mem))
    add("llm.load.offloadKVCacheToGpu", None if kv_gpu is None else bool(kv_gpu))
    add("llm.load.llama.autoFit", None if auto_fit is None else bool(auto_fit))
    add("llm.load.numCpuExpertLayersRatio", n_cpu_moe)
    add("llm.load.numExperts", num_experts)
    add("llm.load.useUnifiedKvCache", None if unified_kv is None else bool(unified_kv))
    add("llm.load.llama.contextCheckpoints", ctx_checkpoints)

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


def free_ram_gb():
    rc, out = sh(["powershell", "-NoProfile", "-Command",
                  "[math]::Round((Get-CimInstance Win32_OperatingSystem)"
                  ".FreePhysicalMemory/1MB,2)"], 60)
    try:
        return float(out.strip().splitlines()[-1])
    except Exception:
        return None


def disk_read_bytes(drive):
    """Kumulierte Lesebytes eines Laufwerks - sprachneutral ueber CIM.

    Get-Counter scheidet aus: auf einem deutschen Windows sind die Counter-Pfade
    lokalisiert ('\\LogicalDisk(D:)\\Disk Read Bytes/sec' wirft CounterApiError).
    """
    rc, out = sh(["powershell", "-NoProfile", "-Command",
                  "(Get-CimInstance Win32_PerfRawData_PerfDisk_LogicalDisk "
                  "-Filter \"Name='%s'\").DiskReadBytesPerSec" % drive], 60)
    try:
        return int(out.strip().splitlines()[-1])
    except Exception:
        return None


class Sampler(object):
    """Ein einziger streamender nvidia-smi-Prozess, nur um ungewertete Laeufe.

    Grund siehe TUNING-QWEN-MAX.md Abschnitt 6: eine Fassung, die nvidia-smi
    zweimal pro Sekunde als eigenen Prozess waehrend der gewerteten Laeufe rief,
    drueckte den Median um 20 %.
    """

    FIELDS = ("power.draw,clocks.current.memory,clocks.current.sm,"
              "utilization.gpu,temperature.gpu")

    def __init__(self):
        self.path = os.path.join(os.environ.get("TEMP", "."), "fnext_gpu_trace.csv")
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
        # Bei diesem Modell ist die GPU die meiste Zeit unbeschaeftigt (sie
        # wartet auf die CPU-Experten), deshalb ist die 30-%-Schwelle des
        # 27B-Sweeps hier zu hoch - sie wuerde fast alle Samples verwerfen.
        busy = [r for r in rows if r[3] > 5] or rows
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


def load(timeout=LOAD_TIMEOUT):
    sh([LMS, "unload", "--all"], 600)
    time.sleep(3)
    t0 = time.time()
    rc, out = sh([LMS, "load", MODEL_KEY, "--identifier", IDENT, "-y"], timeout)
    ok = "loaded successfully" in out
    return ok, round(time.time() - t0, 1), out[-500:]


SHORT = ("Erklaere in genau fuenf Saetzen, wie ein KV-Cache in einem "
         "Transformer-Modell funktioniert.")


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else round((s[n // 2 - 1] + s[n // 2]) / 2.0, 2)


def measure(runs=6, gen_tokens=128, deep_tokens=8000):
    """Ein Aufwaermlauf, dann 'runs' gewertete Laeufe ohne jede Nebenlast.

    Zeitlimit pro Lauf: bei ~5,6 tok/s dauert ein 128-Token-Lauf rund 23 s. Wer
    240 s braucht, ist zehnfach langsamer und als Konfiguration unbrauchbar -
    ohne Limit haengt der Sweep dort minutenlang.
    """
    try:
        bench.run(IDENT, SHORT, max_tokens=48, timeout=300)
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
        "ttft_s": round(sum(t for t in ttfts if t) / max(1, len([t for t in ttfts if t])), 3),
    }

    # Langkontext-Lauf: bei MoE-Modellen kann sich das Bild mit gefuelltem
    # Kontext drehen (siehe q-kv-q4-262k in Runde Qwen-Max).
    try:
        deep = bench.run(IDENT, bench.prompt_of_tokens(deep_tokens) +
                         "\n\nFasse den obigen Text in drei Saetzen zusammen.",
                         max_tokens=64, timeout=600)
        res["deep_prompt_tokens"] = deep.get("prompt_tokens")
        res["deep_gen_tok_s"] = round(deep["tok_s"], 2) if deep.get("tok_s") else None
        if deep.get("ttft_s") and deep.get("prompt_tokens"):
            res["prefill_tok_s"] = round(deep["prompt_tokens"] / deep["ttft_s"], 1)
    except Exception:
        pass
    return res


# Runde 1 dieses Sweeps hat die Offload-Achse grob abgesteckt:
#
#     autoFit  5.46 tok/s   19 827 MiB VRAM
#     0.25     6.44         25 009
#     0.35     2.19         32 202     <- Klippe
#
# Bei 0.35 ist das VRAM praktisch voll (32 202 von 32 623 MiB) und der Durchsatz
# bricht auf ein Drittel ein, obwohl die Karte dort voll boostet (13 214 MHz
# Speichertakt, 62 W statt 29 W). Es ist also nicht der Takt, sondern der
# Ueberlauf: was nicht mehr ins VRAM passt, wandert bei jedem Token ueber PCIe.
#
# Daraus folgt die Strategie von Runde 2: so nah wie moeglich an die Klippe, ohne
# sie zu ueberschreiten - und den KV-Cache verkleinern, um die Klippe nach oben zu
# verschieben. Bei 262k Kontext belegt der q8_0-Cache rund 3 GB VRAM; mit 32k
# Kontext steht dieser Platz fuer Gewichte zur Verfuegung, was eine hoehere Ratio
# erlaubt. Rechnerisch entsprechen 0.01 Ratio etwa 720 MiB.
CONFIGS = [
    ("f-gpu-0.28",        dict(offload=0.28, auto_fit=False)),
    ("f-gpu-0.30",        dict(offload=0.30, auto_fit=False)),
    ("f-gpu-0.32",        dict(offload=0.32, auto_fit=False)),
    ("f-gpu-0.25-wdh",    dict(offload=0.25, auto_fit=False)),
    ("f-ctx32k-gpu-0.30", dict(ctx=32768, offload=0.30, auto_fit=False)),
    ("f-ctx32k-gpu-0.33", dict(ctx=32768, offload=0.33, auto_fit=False)),
    ("f-ctx32k-gpu-0.36", dict(ctx=32768, offload=0.36, auto_fit=False)),
    # Runde 3. Auswertung von Runde 2: die Klippe haengt nicht an der Ratio,
    # sondern am absoluten VRAM - sowohl 0.35 bei 262k (32 202 MiB) als auch 0.36
    # bei 32k (32 130 MiB) brechen auf ~2,2 tok/s ein, waehrend 0.33 bei 29 179 MiB
    # den Bestwert liefert. Die Regel lautet also: so viele Gewichte wie moeglich
    # auf die GPU, solange das VRAM unter rund 31 GB bleibt.
    #
    # Daraus folgt ein noch ungetesteter Hebel: ein kleinerer KV-Cache gibt VRAM
    # frei, das sich in Gewichte umsetzen laesst - und zwar OHNE den Kontext zu
    # opfern. q4_0 statt q8_0 spart bei 262k rund 1,5 GB, was etwa 0.02 Ratio
    # entspricht.
    ("f-kvq4-gpu-0.33",      dict(offload=0.33, auto_fit=False,
                                 kcache="q4_0", vcache="q4_0")),
    ("f-kvq4-gpu-0.35",      dict(offload=0.35, auto_fit=False,
                                 kcache="q4_0", vcache="q4_0")),
    # Guenstige Achsen auf der besten bis dahin bekannten Ratio.
    ("f-gpu-0.30-threads16", dict(offload=0.30, auto_fit=False, threads=16)),
    ("f-gpu-0.30-threads8",  dict(offload=0.30, auto_fit=False, threads=8)),
    ("f-gpu-0.30-physbatch-512", dict(offload=0.30, auto_fit=False, phys_batch=512)),

    # Runde 4. Unerwarteter Fund aus Runde 3: threads=8 liefert 7,89 gegen 7,51
    # bei Standard-Threads (gleiche Ratio 0.30) - und ohne die Ausreisser nach
    # unten, die sonst fast jeden Lauf durchziehen.
    #
    # Dafuer gibt es einen Mechanismus, nicht nur eine Zahl: Der 5950X hat zwei
    # CCDs mit je 8 Kernen. Mit 8 Threads bleibt die Arbeit auf einem CCD, und
    # der Verkehr ueber die Infinity Fabric zwischen den Chiplets entfaellt. Bei
    # einer bandbreitenlimitierten Last ist genau das der teure Anteil.
    #
    # Die Hypothese sagt vorher: 4 und 6 Threads aehnlich gut, 12 schlechter
    # (weil sie wieder ueber beide CCDs verteilt werden). Genau das wird geprueft
    # - und die beste Threadzahl anschliessend mit der besten Ratio kombiniert.
    ("f-gpu-0.30-threads4",  dict(offload=0.30, auto_fit=False, threads=4)),
    ("f-gpu-0.30-threads6",  dict(offload=0.30, auto_fit=False, threads=6)),
    ("f-gpu-0.30-threads12", dict(offload=0.30, auto_fit=False, threads=12)),
    ("f-gpu-0.30-threads8-wdh", dict(offload=0.30, auto_fit=False, threads=8)),
    ("f-kvq4-gpu-0.33-threads8", dict(offload=0.33, auto_fit=False, threads=8,
                                      kcache="q4_0", vcache="q4_0")),

    # Runde 5. Die CCD-Erklaerung aus Runde 4 traegt nicht: 4 Threads (8,11) sind
    # schneller als 8 (7,89), obwohl beide auf einen CCD passen. Die Kurve faellt
    # monoton mit der Threadzahl - 4 < 6 ~ 8 < 16.
    #
    # Die tragfaehige Deutung: Bei Offload 0.30 liegt der Grossteil der Arbeit auf
    # der GPU. Der verbleibende CPU-Anteil ist rein bandbreitenlimitiert, dort
    # bringen zusaetzliche Threads keine Rechenleistung, sondern nur Konkurrenz um
    # denselben Speichercontroller. Also weiter nach unten tasten.
    ("f-gpu-0.30-threads2",  dict(offload=0.30, auto_fit=False, threads=2)),
    ("f-gpu-0.30-threads3",  dict(offload=0.30, auto_fit=False, threads=3)),
    ("f-gpu-0.30-threads4-wdh", dict(offload=0.30, auto_fit=False, threads=4)),
    # Endkandidat: beste Ratio, bester KV-Cache, beste Threadzahl zusammen.
    ("f-final-kvq4-0.33-t4", dict(offload=0.33, auto_fit=False, threads=4,
                                  kcache="q4_0", vcache="q4_0")),

    # Runde 6. Korrektur zu Runde 5: Nach Trennung der zwei Betriebszustaende ist
    # "threads=4 ist optimal" NICHT belegbar - 4 (8,12/8,00), 6 (8,01) und 8
    # (7,91/7,97) liegen innerhalb des Rauschbodens von 1,5 %. Belegbar ist nur:
    # eine explizite niedrige Threadzahl schlaegt den Standard (7,53) um 5-7 %,
    # und 12/16 sind klar schlechter. Der Median ueber einer zweigipfligen
    # Verteilung belohnt Glueck bei der Taktverteilung, nicht den Parameter.
    #
    # Bleiben die Ladeparameter, die noch nie angefasst wurden. Der interessante
    # darunter ist offloadKVCacheToGpu=false: der KV-Cache wandert in den
    # Hauptspeicher und gibt VRAM frei, das sich in Gewichte umsetzen laesst. Bei
    # dieser Architektur ist der Cache klein (nur 12 der 48 Bloecke sind volle
    # Attention, head_count_kv=2), der Verlust also womoeglich guenstiger als der
    # Gewinn.
    ("f-t4-kvgpu-off",     dict(offload=0.33, auto_fit=False, threads=4,
                                kcache="q4_0", vcache="q4_0", kv_gpu=False)),
    ("f-t4-kvgpu-off-036", dict(offload=0.36, auto_fit=False, threads=4,
                                kcache="q4_0", vcache="q4_0", kv_gpu=False)),
    ("f-t4-0.34",          dict(offload=0.34, auto_fit=False, threads=4,
                                kcache="q4_0", vcache="q4_0")),
    ("f-t4-evalbatch1024", dict(offload=0.33, auto_fit=False, threads=4,
                                kcache="q4_0", vcache="q4_0", eval_batch=1024)),
    ("f-t4-mmap-off",      dict(offload=0.33, auto_fit=False, threads=4,
                                kcache="q4_0", vcache="q4_0", mmap=False)),
    ("f-t4-flash-on",      dict(offload=0.33, auto_fit=False, threads=4,
                                kcache="q4_0", vcache="q4_0", flash=True)),

    # Runde 7 - der eigentliche Hebel, bis hierher uebersehen.
    #
    # Bis Runde 6 wurden ganze Bloecke verschoben. Ein Block wiegt 1,79 GiB, davon
    # 1,74 GiB Experten und nur ~0,05 GiB dichte Anteile (attn_qkv, attn_gate,
    # ssm_*, shexp, hc_*). Die dichten Anteile werden bei JEDEM Token gelesen, die
    # Experten nur zu 10 von 512. Ganze Bloecke zu verschieben koppelt also das
    # Teure ans Billige.
    #
    # numCpuExpertLayersRatio entkoppelt beides: alle 48 Bloecke mit ihren dichten
    # Anteilen auf die GPU (zusammen nur ~2,4 GiB), und nur die Expertengewichte
    # eines einstellbaren Anteils der Bloecke auf der CPU.
    #
    # Ueberschlag der CPU-Lesemenge pro Token:
    #   bisher (17 Bloecke ganz auf GPU):        31/48 * (2,4 + 1,68) ~ 2,6 GiB
    #   alle dichten Teile auf GPU, r = 0,70:    0,70 * 1,68          ~ 1,2 GiB
    #
    # VRAM-Erwartung: 2,4 (dicht) + (1-r)*48*1,74 (Experten) + ~1,5 (KV q4 262k).
    #   r=0,66 -> 30,9    r=0,70 -> 28,9    r=0,74 -> 26,2    r=0,78 -> 22,3
    # Die Klippe liegt bei rund 32,1 GB, also ist r=0,66 die Untergrenze.
    ("f-moe-0.66", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.66,
                        threads=8, kcache="q4_0", vcache="q4_0")),
    ("f-moe-0.70", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.70,
                        threads=8, kcache="q4_0", vcache="q4_0")),
    ("f-moe-0.74", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.74,
                        threads=8, kcache="q4_0", vcache="q4_0")),
    ("f-moe-0.62", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.62,
                        threads=8, kcache="q4_0", vcache="q4_0")),

    # Runde 8. Runde 7 hat den eigentlichen Hebel gefunden:
    #
    #   r=0,66 -> 32 261 MiB ->  1,01 tok/s   (ueber der Klippe)
    #   r=0,70 -> 32 177 MiB ->  4,62 tok/s   (ueber der Klippe)
    #   r=0,74 -> 29 176 MiB -> 17,50 tok/s   <-- mehr als das Doppelte des
    #                                             besten blockweisen Ergebnisses
    #
    # Sobald das VRAM unter die Klippe faellt, greift die richtige Aufteilung:
    # alle dichten Anteile aller 48 Bloecke auf der GPU (attn, ssm, shexp, hc_*),
    # nur die Expertengewichte auf der CPU. Und der Lauf ist zugleich der
    # stabilste der ganzen Messreihe (3 % Spanne, keine Zweigipfligkeit) - die
    # GPU ist endlich beschaeftigt genug, um im Boost zu bleiben.
    #
    # Das Fenster ist eng: zwischen 0,70 (ueberlaufen) und 0,74 (29,2 GB) liegen
    # rund 750 MiB je 0,01. Zielkorridor ist 31-31,5 GB, also r ~ 0,71-0,72.
    ("f-moe-0.72",     dict(offload=1.0, auto_fit=False, n_cpu_moe=0.72,
                            threads=8, kcache="q4_0", vcache="q4_0")),
    ("f-moe-0.73",     dict(offload=1.0, auto_fit=False, n_cpu_moe=0.73,
                            threads=8, kcache="q4_0", vcache="q4_0")),
    ("f-moe-0.74-wdh", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.74,
                            threads=8, kcache="q4_0", vcache="q4_0")),
    # Die Balance hat sich vollstaendig verschoben - jetzt liegt der Grossteil der
    # Rechenarbeit auf der GPU. Die Threadzahl aus Runde 5 gilt damit nicht mehr
    # und muss neu bestimmt werden.
    ("f-moe-0.73-t16", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.73,
                            threads=16, kcache="q4_0", vcache="q4_0")),
    ("f-moe-0.73-t4",  dict(offload=1.0, auto_fit=False, n_cpu_moe=0.73,
                            threads=4, kcache="q4_0", vcache="q4_0")),

    # Runde 9. Im neuen Regime liegen bei r=0,74 noch 3,4 GB VRAM frei. Die Frage
    # ist, ob sich davon Qualitaet kaufen laesst: q4_0 wurde im alten Regime nur
    # gewaehlt, um Platz fuer einen weiteren Block zu schaffen - dieser Zwang ist
    # weg. q8_0 oder f16 waeren bei langen Kontexten genauer.
    #
    # Dazu die Parameter, die bis hierher nie angefasst wurden. Sie stehen im
    # Schema des App-Bundles, nicht in der CLI-Hilfe.
    ("f-moe-0.74-kvq8",    dict(offload=1.0, auto_fit=False, n_cpu_moe=0.74,
                                threads=8, kcache="q8_0", vcache="q8_0")),
    ("f-moe-0.74-kvf16",   dict(offload=1.0, auto_fit=False, n_cpu_moe=0.74,
                                threads=8, kcache=None, vcache=None)),
    ("f-moe-0.76",         dict(offload=1.0, auto_fit=False, n_cpu_moe=0.76,
                                threads=8, kcache="q4_0", vcache="q4_0")),
    ("f-moe-0.74-unifiedkv-off", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.74,
                                      threads=8, kcache="q4_0", vcache="q4_0",
                                      unified_kv=False)),
    ("f-moe-0.74-evalbatch512", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.74,
                                     threads=8, kcache="q4_0", vcache="q4_0",
                                     eval_batch=512)),

    # Runde 10. Aus Runde 9: q8_0-KV kostet keine Geschwindigkeit (17,60 gegen
    # 17,50 mit q4_0), belegt aber 2,2 GB mehr VRAM - der Abstand zur Klippe
    # schrumpft von 3,4 auf 1,2 GB. f16 passt gar nicht mehr (32 124 MiB, 4,80
    # tok/s, sechste Bestaetigung der Schwelle bei ~32,1 GB).
    #
    # Also den genaueren Cache behalten und den Platz woanders holen: ein
    # Expertenblock mehr auf der CPU gibt rund 1,8 GB frei.
    ("f-moe-0.76-kvq8", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.76,
                             threads=8, kcache="q8_0", vcache="q8_0")),
    ("f-moe-0.78-kvq8", dict(offload=1.0, auto_fit=False, n_cpu_moe=0.78,
                             threads=8, kcache="q8_0", vcache="q8_0")),
]


def main():
    only = sys.argv[1:] or None
    for name, params in CONFIGS:
        if only and name not in only:
            continue
        print("\n=== %s %s ===" % (name, params), flush=True)
        write_cfg(**params)
        ok, load_s, out = load()
        if not ok:
            rec = {"config": name, "params": params, "loaded": False,
                   "load_s": load_s, "error": out.strip()[-300:]}
            print("LADEN FEHLGESCHLAGEN nach %ss: %s" % (load_s, out.strip()[-200:]), flush=True)
            io.open(OUT, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
            continue

        d0 = disk_read_bytes("D:")
        rec = {"config": name, "params": params, "loaded": True,
               "load_s": load_s, "vram_mib": vram_mib(),
               "free_ram_gb": free_ram_gb()}
        t0 = time.time()
        rec.update(measure())
        rec["total_s"] = round(time.time() - t0, 1)
        d1 = disk_read_bytes("D:")
        # Belegt, dass das Modell resident blieb und nicht von Platte nachlud.
        if d0 is not None and d1 is not None:
            rec["disk_read_mb_during"] = round((d1 - d0) / 1024.0 / 1024.0, 1)

        # Takterfassung an einem separaten, NICHT gewerteten Lauf.
        with Sampler() as s:
            try:
                bench.run(IDENT, SHORT, max_tokens=96, timeout=300)
            except Exception:
                pass
        rec.update(s.summary())

        io.open(OUT, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec[k] for k in
                          ("config", "gen_tok_s_median", "gen_tok_s_all", "vram_mib",
                           "free_ram_gb", "load_s", "disk_read_mb_during",
                           "memclk_avg", "smclk_avg", "gpu_util_avg", "power_w_avg")
                          if k in rec}), flush=True)


if __name__ == "__main__":
    main()
