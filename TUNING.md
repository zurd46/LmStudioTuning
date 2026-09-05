# Tuning-Protokoll — Qwen3.8 27B Q4_K_M

**Ziel:** maximale Generierungsgeschwindigkeit (tok/s) bei **maximaler Kontextlänge (262 144)**.

Gemessen am 2026-08-20. Jede Konfiguration wurde frisch geladen und identisch vermessen.
Der KV-Cache liegt vorgabegemäß in **allen** Läufen auf `q8_0`.
Rohdaten `results.jsonl`, Sweep `sweep.py`, Messung `bench.py`, dieses Dokument `report.py`.

## Testsystem

| | |
|---|---|
| GPU | NVIDIA RTX PRO 4500 Blackwell — 32 623 MiB VRAM, Treiber 596.59 |
| RAM | 128 GiB |
| Modell | Qwen3.8 27B, GGUF **Q4_K_M** — 16.81 GB Datei, 15.66 GiB Gewichte |
| Architektur | qwen35, dense 27B, Vision + Tool-Use, max. Kontext 262 144 |
| Model-Key | `qwen3.8-27b-q4km` (Hardlink-Import, siehe *Anwenden*) |
| Server | LM Studio auf `localhost:1234`, extern via ngrok |
| Messendpunkt | `POST /api/v0/chat/completions` → `stats.tokens_per_second` |

## Messmethode

| Kennzahl | Vorgehen |
|---|---|
| **tok/s** | kurzer Prompt (~30 Token), 256 Token Generierung, `temperature=0`, 2 Läufe, bester Wert |
| **tok/s @11.6k** | derselbe Ablauf mit 11 655 Token Prompt — Rate bei gefülltem Kontext |
| **Prefill tok/s** | Prompt-Token ÷ Time-to-First-Token im 11.6k-Lauf |
| **VRAM** | `nvidia-smi` direkt nach dem Laden, vor dem ersten Request (KV-Cache ist vorallokiert) |

**Streuung.** Standard und schnellste Konfiguration wurden mehrfach unabhängig neu geladen
und gemessen:

| Konfiguration | Einzelmessungen tok/s | Mittel | Spanne |
|---|---|---:|---:|
| Standard (MTP aus) | 37.45 / 38.68 / 38.95 | **38.36** | 37.45 – 38.95 |
| MTP an, Draft 2 | 39.93 / 39.99 / 40.18 | **40.03** | 39.93 – 40.18 |

Die beiden Gruppen überlappen nicht: die **langsamste** MTP-Messung (39.93) liegt über der
**schnellsten** Standard-Messung (38.95). Der MTP-Gewinn von **+4.4 %** im Mittel ist damit
reproduzierbar und kein Messrauschen. Innerhalb einer Gruppe beträgt die Streuung bis zu
~4.0 %, weshalb Einzeldifferenzen unter ~2 % in der Ergebnistabelle nicht zu interpretieren sind.

## Ergebnisse

Sortiert nach tok/s. Δ bezieht sich auf den **Mittelwert des Standards** (38.36 tok/s) —
die Konfiguration, die vor dem Tuning aktiv war. Zeilen mit `-wdh` sind Wiederholungsmessungen
derselben Einstellung und zeigen die Streuung direkt in der Tabelle.

| # | Konfiguration | Kontext | KV | evalBatch | MTP | parallel | Flash | **tok/s** | **Δ** | tok/s @11.6k | Prefill tok/s | VRAM | Laden |
|---:|---|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `mtp-on-draft2-wdh` | 262 144 | q8_0 | 1024 | an (2) | 1 | Default (an) | **40.18** | +4.7 % | 36.32 | 1485 | 27.6 GiB | 10.6 s |
| 2 | `mtp-on-draft2` | 262 144 | q8_0 | 1024 | an (2) | 1 | Default (an) | **39.99** | +4.2 % | 36.25 | 1473 | 27.5 GiB | 9.8 s |
| 3 | `mtp-on-draft2-wdh2` | 262 144 | q8_0 | 1024 | an (2) | 1 | Default (an) | **39.93** | +4.1 % | 36.00 | 1480 | 27.7 GiB | 9.7 s |
| 4 | `baseline-wdh2` | 262 144 | q8_0 | 1024 | aus | 1 | Default (an) | **38.95** | +1.5 % | 36.73 | 1617 | 25.8 GiB | 9.0 s |
| 5 | `baseline-262k-q8kv` | 262 144 | q8_0 | 1024 | aus | 1 | Default (an) | **38.68** | **Standard** | 36.44 | 1607 | 25.9 GiB | 8.8 s |
| 6 | `evalbatch-2048` | 262 144 | q8_0 | 2048 | aus | 1 | Default (an) | **38.36** | +0.0 % | 36.45 | 1600 | 25.7 GiB | 9.0 s |
| 7 | `evalbatch-4096` | 262 144 | q8_0 | 4096 | aus | 1 | Default (an) | **38.33** | -0.1 % | 36.63 | 1609 | 25.7 GiB | 9.0 s |
| 8 | `kv-q8-flash-on` | 262 144 | q8_0 | 1024 | aus | 1 | an | **38.23** | -0.3 % | 36.23 | 1610 | 25.6 GiB | 9.0 s |
| 9 | `mtp-on-draft4` | 262 144 | q8_0 | 1024 | an (4) | 1 | Default (an) | **38.16** | -0.5 % | 36.50 | 1475 | 27.8 GiB | 9.7 s |
| 10 | `evalbatch-512` | 262 144 | q8_0 | 512 | aus | 1 | Default (an) | **38.07** | -0.8 % | 35.82 | 1583 | 25.7 GiB | 9.0 s |
| 11 | `parallel-2` | 262 144 | q8_0 | 1024 | aus | 2 | Default (an) | **37.79** | -1.5 % | 35.65 | 1570 | 25.8 GiB | 9.2 s |
| 12 | `ctx-32k-referenz` | 32 768 | q8_0 | 1024 | aus | 1 | Default (an) | **37.62** | -1.9 % | 35.89 | 1575 | 17.2 GiB | 8.9 s |
| 13 | `baseline-wdh` | 262 144 | q8_0 | 1024 | aus | 1 | Default (an) | **37.45** | -2.4 % | 35.82 | 1588 | 25.7 GiB | 9.2 s |
| 14 | `mtp-on-draft6-prob0.6` | 262 144 | q8_0 | 1024 | an (6) | 1 | Default (an) | **36.95** | -3.7 % | 31.31 | 1466 | 28.1 GiB | 9.8 s |
| 15 | `mmap-off-keepinmem` | 262 144 | q8_0 | 1024 | aus | 1 | Default (an) | **36.88** | -3.9 % | 34.29 | 1524 | 25.7 GiB | 5.3 s |
| 16 | `kv-q8-flash-off` | 262 144 | q8_0 | 1024 | aus | 1 | **aus** | **lädt nicht** | - | - | - | - | - |

- **Standard vor dem Tuning:** `baseline-262k-q8kv` — **38.68 tok/s**, 25.9 GiB VRAM, Prefill 1607 tok/s.
- **Schnellste Konfiguration:** `mtp-on-draft2-wdh` — **40.18 tok/s** (+4.7 %), 27.6 GiB VRAM.
- `kv-q8-flash-off` bricht beim Laden ab: *„V Cache Quantization requires flash attention“* —
  mit q8_0-KV ist Flash Attention **Pflicht**, nicht optional.

## Alle Parameter je Lauf

Vollständige Load-Konfiguration jedes Laufs. `-` = nicht gesetzt, LM-Studio-Default greift.

| Konfiguration | contextLength | kCache | vCache | evalBatchSize | offloadRatio | numParallelSessions | flashAttention | draftMtp | draftMaxTokens | draftMinTokens | draftMinContinueProb | tryMmap | keepModelInMemory | **tok/s** |
|---|---:|---|---|---:|---:|---:|---|---|---:|---:|---:|---|---|---:|
| `mtp-on-draft2-wdh` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | true | 2 | 0 | 0.75 | - | - | **40.18** |
| `mtp-on-draft2` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | true | 2 | 0 | 0.75 | - | - | **39.99** |
| `mtp-on-draft2-wdh2` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | true | 2 | 0 | 0.75 | - | - | **39.93** |
| `baseline-wdh2` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | false | 2 | 0 | 0.75 | - | - | **38.95** |
| `baseline-262k-q8kv` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | false | 2 | 0 | 0.75 | - | - | **38.68** |
| `evalbatch-2048` | 262 144 | q8_0 | q8_0 | 2048 | 1 | 1 | - | false | 2 | 0 | 0.75 | - | - | **38.36** |
| `evalbatch-4096` | 262 144 | q8_0 | q8_0 | 4096 | 1 | 1 | - | false | 2 | 0 | 0.75 | - | - | **38.33** |
| `kv-q8-flash-on` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | true | false | 2 | 0 | 0.75 | - | - | **38.23** |
| `mtp-on-draft4` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | true | 4 | 0 | 0.75 | - | - | **38.16** |
| `evalbatch-512` | 262 144 | q8_0 | q8_0 | 512 | 1 | 1 | - | false | 2 | 0 | 0.75 | - | - | **38.07** |
| `parallel-2` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 2 | - | false | 2 | 0 | 0.75 | - | - | **37.79** |
| `ctx-32k-referenz` | 32 768 | q8_0 | q8_0 | 1024 | 1 | 1 | - | false | 2 | 0 | 0.75 | - | - | **37.62** |
| `baseline-wdh` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | false | 2 | 0 | 0.75 | - | - | **37.45** |
| `mtp-on-draft6-prob0.6` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | true | 6 | 0 | 0.6 | - | - | **36.95** |
| `mmap-off-keepinmem` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | - | false | 2 | 0 | 0.75 | false | true | **36.88** |
| `kv-q8-flash-off` | 262 144 | q8_0 | q8_0 | 1024 | 1 | 1 | false | false | 2 | 0 | 0.75 | - | - | **lädt nicht** |

## Was die einzelnen Stellschrauben bringen

| Schlüssel | Bedeutung | Befund |
|---|---|---|
| `llm.load.contextLength` | Kontextfenster, bestimmt den vorallokierten KV-Cache | **262 144 kostet keine Geschwindigkeit.** 32 768 war sogar minimal langsamer, also identisch innerhalb der Streuung; 32k spart lediglich 8.6 GiB VRAM. Das Ziel „maximaler Kontext bei maximalem Speed“ ist damit ohne Zielkonflikt erreichbar. |
| `llm.load.llama.kCacheQuantizationType` | Quantisierung Key-Cache | fest `q8_0` (Vorgabe). Erst dadurch passen 262 144 Token in 32 GB. |
| `llm.load.llama.vCacheQuantizationType` | Quantisierung Value-Cache | fest `q8_0`. Erzwingt Flash Attention. |
| `llm.load.llama.flashAttention` | Flash-Attention-Kernel | Muss an sein. Explizit `true` ändert nichts gegenüber Default, `false` verhindert das Laden. |
| `llm.load.llama.evalBatchSize` | Batchgröße der Prompt-Auswertung | **Kein messbarer Effekt.** 512 / 1024 / 2048 / 4096 liegen alle innerhalb der Streuung — auch beim Prefill. |
| `llm.load.llama.acceleration.offloadRatio` | Layer-Anteil auf der GPU | `1` ist Pflicht — bei 15.66 GiB Gewichten auf 32 GB gibt es keinen Grund für Teil-Offload. |
| `llm.load.numParallelSessions` | gleichzeitige Predictions | `2` liegt knapp unter dem Standard, aber innerhalb der Streuung. Für Single-Stream trotzdem auf `1` lassen — der Zweck von `2` ist Durchsatz bei parallelen Requests, nicht Latenz. |
| `llm.load.llama.tryMmap` / `keepModelInMemory` | Ladeverhalten der Gewichte | Kein Gewinn bei tok/s; `mmap=false` lud hier nur schneller (5.3 s statt ~9 s), weil die Gewichte im OS-Cache lagen. Defaults behalten. |
| `llm.load.llama.speculativeDecoding.draftMtp` | Multi-Token-Prediction | siehe nächster Abschnitt |

## MTP (Multi-Token-Prediction)

Qwen3.8 27B bringt MTP-Layer mit; LM Studio nutzt sie über
`llm.load.llama.speculativeDecoding.draftMtp` als modelleigenes spekulatives Decoding —
ohne separates Draft-Modell.

| Einstellung | tok/s | Δ Standard | tok/s @11.6k | Prefill tok/s | VRAM |
|---|---:|---:|---:|---:|---:|
| `baseline-262k-q8kv` | **38.68** | **Standard** | 36.44 | 1607 | 25.9 GiB |
| `mtp-on-draft2` | **39.99** | +4.2 % | 36.25 | 1473 | 27.5 GiB |
| `mtp-on-draft4` | **38.16** | -0.5 % | 36.50 | 1475 | 27.8 GiB |
| `mtp-on-draft6-prob0.6` | **36.95** | -3.7 % | 31.31 | 1466 | 28.1 GiB |

Befund:

- **`draftMaxTokens = 2` ist das Optimum** und die schnellste Konfiguration im gesamten Sweep.
- Mehr Draft-Token schaden: 4 fällt auf Standardniveau zurück, 6 liegt darunter — und im
  11.6k-Lauf bricht 6 auf 31.31 tok/s ein, rund 14 %% unter allen anderen Konfigurationen.
  Verworfene Draft-Token kosten dann mehr, als die akzeptierten einbringen.
- MTP kostet **~1.7 GiB zusätzlichen VRAM** und senkt den Prefill-Durchsatz um ~8 %.
  Bei sehr langen Prompts kann das den Generierungsgewinn auffressen.
- Der Gewinn hängt von der Vorhersagbarkeit des Outputs ab; bei Code und repetitivem Text
  liegt er typischerweise höher als beim freien Fließtext dieses Benchmarks.

## Empfohlene Konfiguration

Maximale Kontextlänge **und** höchste gemessene Geschwindigkeit:

```json
{
  "preset": "",
  "operation": {
    "fields": []
  },
  "load": {
    "fields": [
      {
        "key": "llm.load.contextLength",
        "value": 262144
      },
      {
        "key": "llm.load.numParallelSessions",
        "value": 1
      },
      {
        "key": "llm.load.llama.acceleration.offloadRatio",
        "value": 1
      },
      {
        "key": "llm.load.llama.evalBatchSize",
        "value": 1024
      },
      {
        "key": "llm.load.llama.kCacheQuantizationType",
        "value": {
          "checked": true,
          "value": "q8_0"
        }
      },
      {
        "key": "llm.load.llama.vCacheQuantizationType",
        "value": {
          "checked": true,
          "value": "q8_0"
        }
      },
      {
        "key": "llm.load.llama.speculativeDecoding.draftMtp",
        "value": true
      },
      {
        "key": "llm.load.llama.speculativeDecoding.draftSimple",
        "value": false
      },
      {
        "key": "llm.load.llama.speculativeDecoding.draftMaxTokens",
        "value": 2
      },
      {
        "key": "llm.load.llama.speculativeDecoding.draftMinTokens",
        "value": 0
      },
      {
        "key": "llm.load.llama.speculativeDecoding.draftMinContinueProbability",
        "value": 0.75
      }
    ]
  }
}
```

Das ist exakt die vermessene Konfiguration `mtp-on-draft2`. `evalBatchSize` steht auf 1024,
weil dieser Wert mitgemessen wurde — 512 bis 4096 sind gleichwertig.

Wenn der Prefill wichtiger ist als die Generierungsrate (sehr lange Prompts, RAG),
`draftMtp` auf `false` setzen — das kostet ~3 % tok/s, bringt ~8 % Prefill und spart 1.7 GiB VRAM.

## Aktueller Stand (angewendet)

Die empfohlene Konfiguration ist auf diesem Rechner **aktiv**:

| | |
|---|---|
| API-Identifier | `qwen/qwen3.8-27b` — unverändert, externe Clients über ngrok merken nichts |
| Geladenes Modell | `qwen3.8-27b-q4km` (Q4_K_M, Hardlink) |
| Kontext | 262 144 |
| MTP | an, Draft 2 |
| Vision / Tool-Use | beides aktiv |
| VRAM | 28.6 GiB von 31.9 GiB |
| **Kontrollmessung** | **39.67 / 39.49 tok/s** (Standard-Mittel: 38.36) |

Zwei Dinge wurden dafür an der LM-Studio-Installation geändert, beide reversibel:

1. **Hardlink-Import** der Q4_K_M-Datei plus mmproj als eigenständiges Modell
   `tuning/Qwen3.8-27B-Q4KM-GGUF` — kein zusätzlicher Speicher, Originale unangetastet.
   Rückgängig: Ordner `D:/llmmodelle/tuning/` löschen.
2. **MTP aktiviert** in der Per-Modell-Config des originalen Hub-Modells
   (`lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf.json`).
   Das Original liegt daneben als `.bak-vor-tuning`.

> **Achtung beim Nachladen:** `lms load qwen/qwen3.8-27b` lädt die in der GUI gewählte Variante.
> Steht die auf Q6_K, kommen 21.76 GiB und **21 tok/s** statt 40 — knapp halbe Geschwindigkeit.
> Deshalb wird hier über den eindeutigen Key `qwen3.8-27b-q4km` geladen.

## Anwenden

**Weg 1 — GUI:** Modell im Loader auswählen, Kontext auf 262 144, KV-Cache K und V auf `q8_0`,
Flash Attention an, Speculative Decoding → MTP an mit Draft 2.

**Weg 2 — Config-Datei.** LM Studio liest pro konkretem Modell:

```
%USERPROFILE%/.cache/lm-studio/.internal/user-concrete-model-default-config/<user>/<repo>/<datei>.gguf.json
```

Für das getunte Modell dieses Protokolls:

```
.../user-concrete-model-default-config/tuning/Qwen3.8-27B-Q4KM-GGUF/Qwen3.8-27B-Q4_K_M.gguf.json
```

Die Datei wird sowohl von der GUI als auch von `lms load` ausgewertet — in diesem Sweep war sie
der Hebel für alle Parameter, die das CLI nicht als Flag anbietet. Danach laden:

```bash
lms load qwen3.8-27b-q4km --identifier "qwen/qwen3.8-27b" -y
```

## Warum ein eigener Model-Key

`qwen/qwen3.8-27b` ist ein Hub-Modell mit zwei Varianten (Q6_K, Q4_K_M). Das CLI lädt immer
die in der GUI gewählte Variante und akzeptiert keine Varianten-Keys wie `@q4_k_m`. Damit Q4_K_M
gezielt und skriptbar ansprechbar ist, wurde die Datei per **Hardlink** als eigenständiges
Modell importiert:

```bash
lms import "D:/llmmodelle/lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf" --hard-link --user-repo "tuning/Qwen3.8-27B-Q4KM-GGUF" -y
```

Hardlink heißt: kein zusätzlicher Speicherverbrauch, dieselben Datenblöcke, Original unangetastet.
Rückgängig durch Löschen von `D:/llmmodelle/tuning/`.

## Reproduzieren

```bash
.venv/Scripts/python.exe sweep.py                  # alle Konfigurationen messen
.venv/Scripts/python.exe sweep.py mtp-on-draft2    # nur eine
.venv/Scripts/python.exe report.py                 # dieses Dokument neu erzeugen
```

Zugangsdaten: [LMSTUDIO.md](LMSTUDIO.md) · Modellübersicht: [MODELS.md](MODELS.md)
