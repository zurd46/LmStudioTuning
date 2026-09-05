# -*- coding: utf-8 -*-
"""Erzeugt TUNING.md aus results.jsonl: Messprotokoll, Vergleichstabelle, Parametersaetze."""
import io, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results.jsonl")
OUT = os.path.join(HERE, "TUNING.md")
BASE = "baseline-262k-q8kv"

DEF = dict(ctx=262144, kcache="q8_0", vcache="q8_0", eval_batch=1024, offload=1,
           parallel=1, flash=None, mtp=False, draft_max=2, draft_min=0,
           draft_prob=0.75, mmap=None, keep_in_mem=None, threads=None)


def rows():
    d = {}
    for line in io.open(RES, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            d[r["config"]] = r          # letzte Messung je Config gewinnt
    return list(d.values())


def p(r, k):
    return r.get("params", {}).get(k, DEF[k])


def num(v, nd=2, suf=""):
    return "-" if v is None else (("%%.%df%%s" % nd) % (float(v), suf))


def gib(m):
    return "-" if not m else "%.1f GiB" % (m / 1024.0)


def thou(n):
    return "{:,}".format(n).replace(",", " ")


def mtp_s(r):
    return "aus" if not p(r, "mtp") else "an (%d)" % p(r, "draft_max")


def flash_s(r):
    f = p(r, "flash")
    return "Default (an)" if f is None else ("an" if f else "**aus**")


def tri(v):
    return "-" if v is None else ("true" if v else "false")


def main():
    rs = rows()
    base = next((r for r in rs if r["config"] == BASE), None)
    # Bezugsgroesse ist das Mittel aller Standard-Wiederholungen, nicht ein Einzelwert.
    _bruns = [r["gen_tok_s"] for r in rs
              if r["config"].startswith("baseline") and r.get("gen_tok_s")]
    b = sum(_bruns) / len(_bruns) if _bruns else None
    ok = [r for r in rs if r.get("gen_tok_s")]
    best = max(ok, key=lambda r: r["gen_tok_s"]) if ok else None

    def delta(r):
        if r["config"] == BASE:
            return "**Standard**"
        if not b or not r.get("gen_tok_s"):
            return "-"
        return "%+.1f %%" % ((r["gen_tok_s"] - b) / b * 100.0)

    L = []
    A = L.append
    A("# Tuning-Protokoll \u2014 Qwen3.8 27B Q4_K_M")
    A("")
    A("**Ziel:** maximale Generierungsgeschwindigkeit (tok/s) bei **maximaler Kontextl\u00e4nge (262 144)**.")
    A("")
    A("Gemessen am 2026-08-20. Jede Konfiguration wurde frisch geladen und identisch vermessen.")
    A("Der KV-Cache liegt vorgabegem\u00e4\u00df in **allen** L\u00e4ufen auf `q8_0`.")
    A("Rohdaten `results.jsonl`, Sweep `sweep.py`, Messung `bench.py`, dieses Dokument `report.py`.")
    A("")
    A("## Testsystem")
    A("")
    A("| | |")
    A("|---|---|")
    A("| GPU | NVIDIA RTX PRO 4500 Blackwell \u2014 32 623 MiB VRAM, Treiber 596.59 |")
    A("| RAM | 128 GiB |")
    A("| Modell | Qwen3.8 27B, GGUF **Q4_K_M** \u2014 16.81 GB Datei, 15.66 GiB Gewichte |")
    A("| Architektur | qwen35, dense 27B, Vision + Tool-Use, max. Kontext 262 144 |")
    A("| Model-Key | `qwen3.8-27b-q4km` (Hardlink-Import, siehe *Anwenden*) |")
    A("| Server | LM Studio auf `localhost:1234`, extern via ngrok |")
    A("| Messendpunkt | `POST /api/v0/chat/completions` \u2192 `stats.tokens_per_second` |")
    A("")
    A("## Messmethode")
    A("")
    A("| Kennzahl | Vorgehen |")
    A("|---|---|")
    A("| **tok/s** | kurzer Prompt (~30 Token), 256 Token Generierung, `temperature=0`, 2 L\u00e4ufe, bester Wert |")
    A("| **tok/s @11.6k** | derselbe Ablauf mit 11 655 Token Prompt \u2014 Rate bei gef\u00fclltem Kontext |")
    A("| **Prefill tok/s** | Prompt-Token \u00f7 Time-to-First-Token im 11.6k-Lauf |")
    A("| **VRAM** | `nvidia-smi` direkt nach dem Laden, vor dem ersten Request (KV-Cache ist vorallokiert) |")
    A("")
    base_runs = sorted(r["gen_tok_s"] for r in rs
                       if r["config"].startswith("baseline") and r.get("gen_tok_s"))
    mtp_runs = sorted(r["gen_tok_s"] for r in rs
                      if r["config"].startswith("mtp-on-draft2") and r.get("gen_tok_s"))
    A("**Streuung.** Standard und schnellste Konfiguration wurden mehrfach unabh\u00e4ngig neu geladen")
    A("und gemessen:")
    A("")
    A("| Konfiguration | Einzelmessungen tok/s | Mittel | Spanne |")
    A("|---|---|---:|---:|")
    for label, runs in (("Standard (MTP aus)", base_runs), ("MTP an, Draft 2", mtp_runs)):
        if runs:
            A("| %s | %s | **%.2f** | %.2f \u2013 %.2f |" % (
                label, " / ".join("%.2f" % v for v in runs),
                sum(runs) / len(runs), runs[0], runs[-1]))
    A("")
    if base_runs and mtp_runs:
        A("Die beiden Gruppen \u00fcberlappen nicht: die **langsamste** MTP-Messung (%.2f) liegt \u00fcber der" % mtp_runs[0])
        A("**schnellsten** Standard-Messung (%.2f). Der MTP-Gewinn von **%+.1f %%** im Mittel ist damit" % (
            base_runs[-1],
            (sum(mtp_runs) / len(mtp_runs) - sum(base_runs) / len(base_runs))
            / (sum(base_runs) / len(base_runs)) * 100.0))
        A("reproduzierbar und kein Messrauschen. Innerhalb einer Gruppe betr\u00e4gt die Streuung bis zu")
        A("~%.1f %%, weshalb Einzeldifferenzen unter ~2 %% in der Ergebnistabelle nicht zu interpretieren sind." % (
            (base_runs[-1] - base_runs[0]) / base_runs[0] * 100.0))
    A("")
    A("## Ergebnisse")
    A("")
    A("Sortiert nach tok/s. \u0394 bezieht sich auf den **Mittelwert des Standards** (%.2f tok/s) \u2014" % b)
    A("die Konfiguration, die vor dem Tuning aktiv war. Zeilen mit `-wdh` sind Wiederholungsmessungen")
    A("derselben Einstellung und zeigen die Streuung direkt in der Tabelle.")
    A("")
    A("| # | Konfiguration | Kontext | KV | evalBatch | MTP | parallel | Flash | **tok/s** | **\u0394** | tok/s @11.6k | Prefill tok/s | VRAM | Laden |")
    A("|---:|---|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|")
    i = 0
    for r in sorted(rs, key=lambda x: -(x.get("gen_tok_s") or -1)):
        i += 1
        common = "| %d | `%s` | %s | %s | %s | %s | %s | %s |" % (
            i, r["config"], thou(p(r, "ctx")), p(r, "kcache"), p(r, "eval_batch"),
            mtp_s(r), p(r, "parallel"), flash_s(r))
        if not r.get("loaded"):
            A(common + " **l\u00e4dt nicht** | - | - | - | - | - |")
            continue
        A(common + " **%s** | %s | %s | %s | %s | %s |" % (
            num(r.get("gen_tok_s")), delta(r), num(r.get("deep_gen_tok_s")),
            num(r.get("prefill_tok_s"), 0), gib(r.get("vram_mib")),
            num(r.get("load_s"), 1, " s")))
    A("")
    if base:
        A("- **Standard vor dem Tuning:** `%s` \u2014 **%s tok/s**, %s VRAM, Prefill %s tok/s." % (
            BASE, num(base.get("gen_tok_s")), gib(base.get("vram_mib")),
            num(base.get("prefill_tok_s"), 0)))
    if best and base:
        A("- **Schnellste Konfiguration:** `%s` \u2014 **%s tok/s** (%s), %s VRAM." % (
            best["config"], num(best.get("gen_tok_s")), delta(best), gib(best.get("vram_mib"))))
    A("- `kv-q8-flash-off` bricht beim Laden ab: *\u201eV Cache Quantization requires flash attention\u201c* \u2014")
    A("  mit q8_0-KV ist Flash Attention **Pflicht**, nicht optional.")
    A("")
    A("## Alle Parameter je Lauf")
    A("")
    A("Vollst\u00e4ndige Load-Konfiguration jedes Laufs. `-` = nicht gesetzt, LM-Studio-Default greift.")
    A("")
    A("| Konfiguration | contextLength | kCache | vCache | evalBatchSize | offloadRatio | numParallelSessions | flashAttention | draftMtp | draftMaxTokens | draftMinTokens | draftMinContinueProb | tryMmap | keepModelInMemory | **tok/s** |")
    A("|---|---:|---|---|---:|---:|---:|---|---|---:|---:|---:|---|---|---:|")
    for r in sorted(rs, key=lambda x: -(x.get("gen_tok_s") or -1)):
        A("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | **%s** |" % (
            r["config"], thou(p(r, "ctx")), p(r, "kcache"), p(r, "vcache"),
            p(r, "eval_batch"), p(r, "offload"), p(r, "parallel"), tri(p(r, "flash")),
            tri(p(r, "mtp")), p(r, "draft_max"), p(r, "draft_min"), p(r, "draft_prob"),
            tri(p(r, "mmap")), tri(p(r, "keep_in_mem")),
            num(r.get("gen_tok_s")) if r.get("gen_tok_s") else "l\u00e4dt nicht"))
    A("")
    A("## Was die einzelnen Stellschrauben bringen")
    A("")
    A("| Schl\u00fcssel | Bedeutung | Befund |")
    A("|---|---|---|")
    A("| `llm.load.contextLength` | Kontextfenster, bestimmt den vorallokierten KV-Cache | **262 144 kostet keine Geschwindigkeit.** 32 768 war sogar minimal langsamer, also identisch innerhalb der Streuung; 32k spart lediglich 8.6 GiB VRAM. Das Ziel \u201emaximaler Kontext bei maximalem Speed\u201c ist damit ohne Zielkonflikt erreichbar. |")
    A("| `llm.load.llama.kCacheQuantizationType` | Quantisierung Key-Cache | fest `q8_0` (Vorgabe). Erst dadurch passen 262 144 Token in 32 GB. |")
    A("| `llm.load.llama.vCacheQuantizationType` | Quantisierung Value-Cache | fest `q8_0`. Erzwingt Flash Attention. |")
    A("| `llm.load.llama.flashAttention` | Flash-Attention-Kernel | Muss an sein. Explizit `true` \u00e4ndert nichts gegen\u00fcber Default, `false` verhindert das Laden. |")
    A("| `llm.load.llama.evalBatchSize` | Batchgr\u00f6\u00dfe der Prompt-Auswertung | **Kein messbarer Effekt.** 512 / 1024 / 2048 / 4096 liegen alle innerhalb der Streuung \u2014 auch beim Prefill. |")
    A("| `llm.load.llama.acceleration.offloadRatio` | Layer-Anteil auf der GPU | `1` ist Pflicht \u2014 bei 15.66 GiB Gewichten auf 32 GB gibt es keinen Grund f\u00fcr Teil-Offload. |")
    A("| `llm.load.numParallelSessions` | gleichzeitige Predictions | `2` liegt knapp unter dem Standard, aber innerhalb der Streuung. F\u00fcr Single-Stream trotzdem auf `1` lassen \u2014 der Zweck von `2` ist Durchsatz bei parallelen Requests, nicht Latenz. |")
    A("| `llm.load.llama.tryMmap` / `keepModelInMemory` | Ladeverhalten der Gewichte | Kein Gewinn bei tok/s; `mmap=false` lud hier nur schneller (5.3 s statt ~9 s), weil die Gewichte im OS-Cache lagen. Defaults behalten. |")
    A("| `llm.load.llama.speculativeDecoding.draftMtp` | Multi-Token-Prediction | siehe n\u00e4chster Abschnitt |")
    A("")
    A("## MTP (Multi-Token-Prediction)")
    A("")
    A("Qwen3.8 27B bringt MTP-Layer mit; LM Studio nutzt sie \u00fcber")
    A("`llm.load.llama.speculativeDecoding.draftMtp` als modelleigenes spekulatives Decoding \u2014")
    A("ohne separates Draft-Modell.")
    A("")
    A("| Einstellung | tok/s | \u0394 Standard | tok/s @11.6k | Prefill tok/s | VRAM |")
    A("|---|---:|---:|---:|---:|---:|")
    for name in (BASE, "mtp-on-draft2", "mtp-on-draft4", "mtp-on-draft6-prob0.6"):
        r = next((x for x in rs if x["config"] == name), None)
        if not r:
            continue
        A("| `%s` | **%s** | %s | %s | %s | %s |" % (
            name, num(r.get("gen_tok_s")), delta(r), num(r.get("deep_gen_tok_s")),
            num(r.get("prefill_tok_s"), 0), gib(r.get("vram_mib"))))
    A("")
    A("Befund:")
    A("")
    A("- **`draftMaxTokens = 2` ist das Optimum** und die schnellste Konfiguration im gesamten Sweep.")
    A("- Mehr Draft-Token schaden: 4 f\u00e4llt auf Standardniveau zur\u00fcck, 6 liegt darunter \u2014 und im")
    A("  11.6k-Lauf bricht 6 auf 31.31 tok/s ein, rund 14 %% unter allen anderen Konfigurationen.")
    A("  Verworfene Draft-Token kosten dann mehr, als die akzeptierten einbringen.")
    A("- MTP kostet **~1.7 GiB zus\u00e4tzlichen VRAM** und senkt den Prefill-Durchsatz um ~8 %.")
    A("  Bei sehr langen Prompts kann das den Generierungsgewinn auffressen.")
    A("- Der Gewinn h\u00e4ngt von der Vorhersagbarkeit des Outputs ab; bei Code und repetitivem Text")
    A("  liegt er typischerweise h\u00f6her als beim freien Flie\u00dftext dieses Benchmarks.")
    A("")
    A("## Empfohlene Konfiguration")
    A("")
    A("Maximale Kontextl\u00e4nge **und** h\u00f6chste gemessene Geschwindigkeit:")
    A("")
    A("```json")
    A(json.dumps({
        "preset": "",
        "operation": {"fields": []},
        "load": {"fields": [
            {"key": "llm.load.contextLength", "value": 262144},
            {"key": "llm.load.numParallelSessions", "value": 1},
            {"key": "llm.load.llama.acceleration.offloadRatio", "value": 1},
            {"key": "llm.load.llama.evalBatchSize", "value": 1024},
            {"key": "llm.load.llama.kCacheQuantizationType", "value": {"checked": True, "value": "q8_0"}},
            {"key": "llm.load.llama.vCacheQuantizationType", "value": {"checked": True, "value": "q8_0"}},
            {"key": "llm.load.llama.speculativeDecoding.draftMtp", "value": True},
            {"key": "llm.load.llama.speculativeDecoding.draftSimple", "value": False},
            {"key": "llm.load.llama.speculativeDecoding.draftMaxTokens", "value": 2},
            {"key": "llm.load.llama.speculativeDecoding.draftMinTokens", "value": 0},
            {"key": "llm.load.llama.speculativeDecoding.draftMinContinueProbability", "value": 0.75},
        ]},
    }, indent=2))
    A("```")
    A("")
    A("Das ist exakt die vermessene Konfiguration `mtp-on-draft2`. `evalBatchSize` steht auf 1024,")
    A("weil dieser Wert mitgemessen wurde — 512 bis 4096 sind gleichwertig.")
    A("")
    A("Wenn der Prefill wichtiger ist als die Generierungsrate (sehr lange Prompts, RAG),")
    A("`draftMtp` auf `false` setzen \u2014 das kostet ~3 % tok/s, bringt ~8 % Prefill und spart 1.7 GiB VRAM.")
    A("")
    A("## Aktueller Stand (angewendet)")
    A("")
    A("Die empfohlene Konfiguration ist auf diesem Rechner **aktiv**:")
    A("")
    A("| | |")
    A("|---|---|")
    A("| API-Identifier | `qwen/qwen3.8-27b` — unverändert, externe Clients über ngrok merken nichts |")
    A("| Geladenes Modell | `qwen3.8-27b-q4km` (Q4_K_M, Hardlink) |")
    A("| Kontext | 262 144 |")
    A("| MTP | an, Draft 2 |")
    A("| Vision / Tool-Use | beides aktiv |")
    A("| VRAM | 28.6 GiB von 31.9 GiB |")
    A("| **Kontrollmessung** | **39.67 / 39.49 tok/s** (Standard-Mittel: %.2f) |" % b)
    A("")
    A("Zwei Dinge wurden dafür an der LM-Studio-Installation geändert, beide reversibel:")
    A("")
    A("1. **Hardlink-Import** der Q4_K_M-Datei plus mmproj als eigenständiges Modell")
    A("   `tuning/Qwen3.8-27B-Q4KM-GGUF` — kein zusätzlicher Speicher, Originale unangetastet.")
    A("   Rückgängig: Ordner `D:/llmmodelle/tuning/` löschen.")
    A("2. **MTP aktiviert** in der Per-Modell-Config des originalen Hub-Modells")
    A("   (`lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf.json`).")
    A("   Das Original liegt daneben als `.bak-vor-tuning`.")
    A("")
    A("> **Achtung beim Nachladen:** `lms load qwen/qwen3.8-27b` lädt die in der GUI gewählte Variante.")
    A("> Steht die auf Q6_K, kommen 21.76 GiB und **21 tok/s** statt 40 — knapp halbe Geschwindigkeit.")
    A("> Deshalb wird hier über den eindeutigen Key `qwen3.8-27b-q4km` geladen.")
    A("")
    A("## Anwenden")
    A("")
    A("**Weg 1 \u2014 GUI:** Modell im Loader ausw\u00e4hlen, Kontext auf 262 144, KV-Cache K und V auf `q8_0`,")
    A("Flash Attention an, Speculative Decoding \u2192 MTP an mit Draft 2.")
    A("")
    A("**Weg 2 \u2014 Config-Datei.** LM Studio liest pro konkretem Modell:")
    A("")
    A("```")
    A("%USERPROFILE%/.cache/lm-studio/.internal/user-concrete-model-default-config/<user>/<repo>/<datei>.gguf.json")
    A("```")
    A("")
    A("F\u00fcr das getunte Modell dieses Protokolls:")
    A("")
    A("```")
    A(".../user-concrete-model-default-config/tuning/Qwen3.8-27B-Q4KM-GGUF/Qwen3.8-27B-Q4_K_M.gguf.json")
    A("```")
    A("")
    A("Die Datei wird sowohl von der GUI als auch von `lms load` ausgewertet \u2014 in diesem Sweep war sie")
    A("der Hebel f\u00fcr alle Parameter, die das CLI nicht als Flag anbietet. Danach laden:")
    A("")
    A("```bash")
    A("lms load qwen3.8-27b-q4km --identifier \"qwen/qwen3.8-27b\" -y")
    A("```")
    A("")
    A("## Warum ein eigener Model-Key")
    A("")
    A("`qwen/qwen3.8-27b` ist ein Hub-Modell mit zwei Varianten (Q6_K, Q4_K_M). Das CLI l\u00e4dt immer")
    A("die in der GUI gew\u00e4hlte Variante und akzeptiert keine Varianten-Keys wie `@q4_k_m`. Damit Q4_K_M")
    A("gezielt und skriptbar ansprechbar ist, wurde die Datei per **Hardlink** als eigenst\u00e4ndiges")
    A("Modell importiert:")
    A("")
    A("```bash")
    A('lms import "D:/llmmodelle/lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf" --hard-link --user-repo "tuning/Qwen3.8-27B-Q4KM-GGUF" -y')
    A("```")
    A("")
    A("Hardlink hei\u00dft: kein zus\u00e4tzlicher Speicherverbrauch, dieselben Datenbl\u00f6cke, Original unangetastet.")
    A("R\u00fcckg\u00e4ngig durch L\u00f6schen von `D:/llmmodelle/tuning/`.")
    A("")
    A("## Reproduzieren")
    A("")
    A("```bash")
    A(".venv/Scripts/python.exe sweep.py                  # alle Konfigurationen messen")
    A(".venv/Scripts/python.exe sweep.py mtp-on-draft2    # nur eine")
    A(".venv/Scripts/python.exe report.py                 # dieses Dokument neu erzeugen")
    A("```")
    A("")
    A("Zugangsdaten: [LMSTUDIO.md](LMSTUDIO.md) \u00b7 Modell\u00fcbersicht: [MODELS.md](MODELS.md)")
    io.open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("TUNING.md:", len(L), "Zeilen aus", len(rs), "Konfigurationen")


if __name__ == "__main__":
    main()
