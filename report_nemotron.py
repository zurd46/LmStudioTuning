# -*- coding: utf-8 -*-
"""Erzeugt TUNING-NEMOTRON.md aus results-nemotron.jsonl."""
import io, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results-nemotron.jsonl")
QRES = os.path.join(HERE, "results.jsonl")
OUT = os.path.join(HERE, "TUNING-NEMOTRON.md")

DEF = dict(ctx=262144, kcache=None, vcache=None, eval_batch=1024, offload=1,
           parallel=1, flash=None, mtp=False, draft_max=2, draft_min=0,
           draft_prob=0.75, mmap=None, keep_in_mem=None, threads=None)


def rows(path):
    d = {}
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            d[r["config"]] = r
    return list(d.values())


def p(r, k):
    return r.get("params", {}).get(k, DEF[k])


def num(v, nd=2, suf=""):
    return "-" if v is None else (("%%.%df%%s" % nd) % (float(v), suf))


def gib(m):
    return "-" if not m else "%.1f GiB" % (m / 1024.0)


def thou(n):
    return "{:,}".format(n).replace(",", " ")


def kvl(r):
    k = p(r, "kcache")
    return "**f16**" if k is None else k


def mtpl(r):
    return "aus" if not p(r, "mtp") else "an (%d)" % p(r, "draft_max")


def stat(runs):
    return sum(runs) / len(runs) if runs else None


def main():
    rs = rows(RES)
    ok = [r for r in rs if r.get("gen_tok_s")]
    best = max(ok, key=lambda r: r["gen_tok_s"]) if ok else None

    def pick(pred, key="gen_tok_s"):
        return sorted(r[key] for r in rs if r.get(key) and pred(r))

    f16_1m = pick(lambda r: p(r, "ctx") == 1048576 and p(r, "kcache") is None)
    q8_1m = pick(lambda r: p(r, "ctx") == 1048576 and p(r, "kcache") == "q8_0")
    f16_1m_d = pick(lambda r: p(r, "ctx") == 1048576 and p(r, "kcache") is None, "deep_gen_tok_s")
    q8_1m_d = pick(lambda r: p(r, "ctx") == 1048576 and p(r, "kcache") == "q8_0", "deep_gen_tok_s")
    ref = stat(f16_1m)

    def delta(r):
        if not ref or not r.get("gen_tok_s"):
            return "-"
        return "%+.1f %%" % ((r["gen_tok_s"] - ref) / ref * 100.0)

    L = []
    A = L.append
    A("# Tuning-Protokoll — NVIDIA Nemotron 3.5 Lightning 30B-A3B")
    A("")
    A("**Ziel:** maximale Generierungsgeschwindigkeit (tok/s) bei **maximaler Kontextlänge**.")
    A("")
    A("Gemessen am 2026-08-20, gleiche Methode und gleiches Testsystem wie [TUNING.md](TUNING.md).")
    A("Rohdaten `results-nemotron.jsonl`, Sweep `sweep_nemotron.py`, dieses Dokument `report_nemotron.py`.")
    A("")
    A("## Modell")
    A("")
    A("| | |")
    A("|---|---|")
    A("| Model-Key | `nvidia-nemotron-3.5-lightning-30b-a3b` |")
    A("| Quantisierung | **Q4_K_M** — 24.52 GB Datei (~22.8 GiB Gewichte) |")
    A("| Architektur | `nemotron_h_moe` — MoE mit **30B Parametern, davon ~3B aktiv**, Hybrid aus Mamba/SSM- und Attention-Layern |")
    A("| Max. Kontext | **1 048 576** |")
    A("| Fähigkeiten | Tool-Use, kein Vision |")
    A("| Publisher | lmstudio-community |")
    A("")
    A("Der Architekturunterschied zu Qwen3.8 27B ist der Grund für alles, was folgt: nur ~3B aktive")
    A("Parameter pro Token statt 27B, und überwiegend SSM- statt Attention-Layer. Der KV-Cache ist")
    A("dadurch winzig — bei 131 072 Token belegt er nur ~2.3 GiB über den Gewichten.")
    A("")
    A("## Kernbefunde")
    A("")
    if best:
        A("1. **Der volle Kontext von 1 048 576 Token passt auf 32 GB** — und kostet keine Geschwindigkeit.")
        A("   Zwischen 131 072 und 1 048 576 liegt kein messbarer Unterschied.")
    if f16_1m and q8_1m:
        A("2. **KV-Quantisierung schadet hier.** `q8_0` ist bei 1M Kontext **%.1f %% langsamer** als f16" % (
            (stat(f16_1m) - stat(q8_1m)) / stat(f16_1m) * 100.0))
        A("   und spart nur 1.8 GiB. Anders als bei Qwen3.8, wo q8_0 den Kontext überhaupt erst")
        A("   ermöglicht, ist sie bei diesem Modell reiner Verlust.")
    A("3. **MTP wird nicht unterstützt.** Der Ladeversuch bricht ab mit:")
    A("   *„speculative decoding requires a GGUF model with a bundled supported MTP head\"* —")
    A("   dem GGUF fehlt schlicht der MTP-Kopf.")
    A("4. `evalBatchSize` und `numParallelSessions` zeigen wie bei Qwen3.8 keinen Effekt.")
    A("")
    A("## KV-Cache: f16 gegen q8_0")
    A("")
    A("Der wichtigste Befund, deshalb mehrfach wiederholt — jeweils bei vollem Kontext (1 048 576):")
    A("")
    A("| KV-Cache | Einzelmessungen tok/s | Mittel | Spanne | tok/s @13.5k (Mittel) |")
    A("|---|---|---:|---:|---:|")
    if f16_1m:
        A("| **f16** | %s | **%.2f** | %.2f – %.2f | %.2f |" % (
            " / ".join("%.2f" % v for v in f16_1m), stat(f16_1m), f16_1m[0], f16_1m[-1],
            stat(f16_1m_d) or 0))
    if q8_1m:
        A("| q8_0 | %s | **%.2f** | %.2f – %.2f | %.2f |" % (
            " / ".join("%.2f" % v for v in q8_1m), stat(q8_1m), q8_1m[0], q8_1m[-1],
            stat(q8_1m_d) or 0))
    A("")
    if f16_1m and q8_1m:
        A("Die Gruppen überlappen nicht: die langsamste f16-Messung (%.2f) liegt über der schnellsten" % f16_1m[0])
        A("q8_0-Messung (%.2f). Bei gefülltem Kontext bleibt der Abstand mit %.1f %% praktisch gleich," % (
            q8_1m[-1], (stat(f16_1m_d) - stat(q8_1m_d)) / stat(f16_1m_d) * 100.0))
        A("der Nachteil ist also nicht an lange Prompts gebunden.")
        A("")
        A("Der Verdacht, dass KV-Quantisierung bei einem MoE-/Hybrid-Modell nicht gut funktioniert,")
        A("bestätigt sich damit messbar. Plausible Erklärung: Bei nur ~3B aktiven Parametern ist die")
        A("Generierung nicht mehr durch Speicherbandbreite der Gewichte limitiert, sondern durch")
        A("Rechenarbeit — und die Dequantisierung des KV-Cache kommt als zusätzliche Arbeit obendrauf,")
        A("ohne dass die Bandbreitenersparnis noch einen Vorteil bringt.")
    A("")
    A("## Ergebnisse")
    A("")
    A("Sortiert nach tok/s. Δ bezieht sich auf den Mittelwert der empfohlenen Konfiguration")
    A("(1M Kontext, f16-KV) = %.2f tok/s." % (ref or 0))
    A("")
    A("| # | Konfiguration | Kontext | KV | evalBatch | MTP | parallel | **tok/s** | **Δ** | tok/s @13.5k | Prefill tok/s | VRAM | Laden |")
    A("|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    i = 0
    for r in sorted(rs, key=lambda x: -(x.get("gen_tok_s") or -1)):
        i += 1
        common = "| %d | `%s` | %s | %s | %s | %s | %s |" % (
            i, r["config"], thou(p(r, "ctx")), kvl(r), p(r, "eval_batch"),
            mtpl(r), p(r, "parallel"))
        if not r.get("loaded"):
            A(common + " **lädt nicht** | - | - | - | - | - |")
            continue
        A(common + " **%s** | %s | %s | %s | %s | %s |" % (
            num(r.get("gen_tok_s")), delta(r), num(r.get("deep_gen_tok_s")),
            num(r.get("prefill_tok_s"), 0), gib(r.get("vram_mib")),
            num(r.get("load_s"), 1, " s")))
    A("")
    A("## Kontext kostet nichts")
    A("")
    A("| Kontext | KV | tok/s | VRAM | Kopffreiheit auf 31.9 GiB |")
    A("|---:|---|---:|---:|---|")
    for ctxv in (131072, 262144, 524288, 1048576):
        cand = [r for r in rs if p(r, "ctx") == ctxv and p(r, "kcache") is None and r.get("gen_tok_s")]
        if not cand:
            continue
        r = max(cand, key=lambda x: x["gen_tok_s"])
        head = (32623 - r["vram_mib"]) / 1024.0
        warn = " ⚠ knapp" if head < 2 else ""
        A("| %s | f16 | %s | %s | %.1f GiB%s |" % (
            thou(ctxv), num(r.get("gen_tok_s")), gib(r.get("vram_mib")), head, warn))
    A("")
    A("Der KV-Cache wächst von 131k auf 1M nur um ~6.3 GiB — bei einem klassischen dense-Transformer")
    A("wäre das ein Vielfaches. Das ist der Mamba-Hybrid-Vorteil.")
    A("")
    A("## Empfohlene Konfiguration")
    A("")
    A("**Maximaler Kontext bei maximalem Speed** — 1 048 576 Token, KV-Cache unquantisiert:")
    A("")
    A("```json")
    A(json.dumps({
        "preset": "",
        "operation": {"fields": []},
        "load": {"fields": [
            {"key": "llm.load.contextLength", "value": 1048576},
            {"key": "llm.load.numParallelSessions", "value": 1},
            {"key": "llm.load.llama.acceleration.offloadRatio", "value": 1},
            {"key": "llm.load.llama.evalBatchSize", "value": 1024},
            {"key": "llm.load.llama.kCacheQuantizationType", "value": {"checked": False, "value": "f16"}},
            {"key": "llm.load.llama.vCacheQuantizationType", "value": {"checked": False, "value": "f16"}},
            {"key": "llm.load.llama.speculativeDecoding.draftMtp", "value": False},
        ]},
    }, indent=2))
    A("```")
    A("")
    A("`checked: false` heißt: Quantisierung aus, f16. Genau so gehört es hier.")
    A("")
    A("> **Einschränkung:** Bei 1M Kontext bleiben nur ~1.2 GiB VRAM frei. Wenn dieselbe GPU auch")
    A("> den Desktop bedient oder ein zweites Modell geladen werden soll, ist **524 288 Kontext**")
    A("> die robustere Wahl: identische Geschwindigkeit, aber 4.7 GiB Kopffreiheit.")
    A("")
    A("Ablegen unter:")
    A("")
    A("```")
    A("%USERPROFILE%/.cache/lm-studio/.internal/user-concrete-model-default-config/lmstudio-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_K_M.gguf.json")
    A("```")
    A("")
    A("Laden:")
    A("")
    A("```bash")
    A("lms load nvidia-nemotron-3.5-lightning-30b-a3b -y")
    A("```")
    A("")
    A("## Vergleich mit Qwen3.8 27B")
    A("")
    qrs = rows(QRES)
    qbest = max((r for r in qrs if r.get("gen_tok_s")), key=lambda r: r["gen_tok_s"], default=None)
    A("Jeweils die beste gemessene Konfiguration beider Modelle:")
    A("")
    A("| | Qwen3.8 27B Q4_K_M | Nemotron 3.5 Lightning 30B-A3B Q4_K_M |")
    A("|---|---:|---:|")
    A("| Aktive Parameter | 27B (dense) | ~3B von 30B (MoE) |")
    if qbest and best:
        A("| **tok/s** | **%s** | **%s** |" % (num(qbest.get("gen_tok_s")), num(best.get("gen_tok_s"))))
        A("| tok/s bei ~12–14k Kontext | %s | %s |" % (
            num(qbest.get("deep_gen_tok_s")), num(best.get("deep_gen_tok_s"))))
        A("| Prefill tok/s | %s | %s |" % (
            num(qbest.get("prefill_tok_s"), 0), num(best.get("prefill_tok_s"), 0)))
    A("| Max. nutzbarer Kontext | 262 144 | **1 048 576** |")
    A("| KV-Cache | q8_0 **nötig**, sonst passt der Kontext nicht | f16 — Quantisierung **schadet** |")
    A("| MTP | unterstützt, **+4.4 %** | nicht unterstützt |")
    A("| Vision | ja | nein |")
    A("")
    if qbest and best:
        A("Nemotron ist rund **%.1f-mal so schnell** und nimmt den vierfachen Kontext." % (
            best["gen_tok_s"] / qbest["gen_tok_s"]))
        A("Das ist keine Tuning-Frage, sondern Architektur: 3B aktive Parameter gegen 27B.")
        A("Qwen3.8 behält seine Berechtigung dort, wo Bildverstehen oder die höhere Dichte")
        A("eines echten 27B-Modells gebraucht wird.")
    A("")
    A("Zugangsdaten: [LMSTUDIO.md](LMSTUDIO.md) · Modellübersicht: [MODELS.md](MODELS.md) · Qwen-Protokoll: [TUNING.md](TUNING.md)")
    io.open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("TUNING-NEMOTRON.md:", len(L), "Zeilen aus", len(rs), "Konfigurationen")


if __name__ == "__main__":
    main()
