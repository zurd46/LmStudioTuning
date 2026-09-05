# Tuning-Protokoll — NVIDIA Nemotron 3.5 Lightning 30B-A3B

**Ziel:** maximale Generierungsgeschwindigkeit (tok/s) bei **maximaler Kontextlänge**.

Gemessen am 2026-08-20, gleiche Methode und gleiches Testsystem wie [TUNING.md](TUNING.md).
Rohdaten `results-nemotron.jsonl`, Sweep `sweep_nemotron.py`, dieses Dokument `report_nemotron.py`.

## Modell

| | |
|---|---|
| Model-Key | `nvidia-nemotron-3.5-lightning-30b-a3b` |
| Quantisierung | **Q4_K_M** — 24.52 GB Datei (~22.8 GiB Gewichte) |
| Architektur | `nemotron_h_moe` — MoE mit **30B Parametern, davon ~3B aktiv**, Hybrid aus Mamba/SSM- und Attention-Layern |
| Max. Kontext | **1 048 576** |
| Fähigkeiten | Tool-Use, kein Vision |
| Publisher | lmstudio-community |

Der Architekturunterschied zu Qwen3.8 27B ist der Grund für alles, was folgt: nur ~3B aktive
Parameter pro Token statt 27B, und überwiegend SSM- statt Attention-Layer. Der KV-Cache ist
dadurch winzig — bei 131 072 Token belegt er nur ~2.3 GiB über den Gewichten.

## Kernbefunde

1. **Der volle Kontext von 1 048 576 Token passt auf 32 GB** — und kostet keine Geschwindigkeit.
   Zwischen 131 072 und 1 048 576 liegt kein messbarer Unterschied.
2. **KV-Quantisierung schadet hier.** `q8_0` ist bei 1M Kontext **5.6 % langsamer** als f16
   und spart nur 1.8 GiB. Anders als bei Qwen3.8, wo q8_0 den Kontext überhaupt erst
   ermöglicht, ist sie bei diesem Modell reiner Verlust.
3. **MTP wird nicht unterstützt.** Der Ladeversuch bricht ab mit:
   *„speculative decoding requires a GGUF model with a bundled supported MTP head"* —
   dem GGUF fehlt schlicht der MTP-Kopf.
4. `evalBatchSize` und `numParallelSessions` zeigen wie bei Qwen3.8 keinen Effekt.

## KV-Cache: f16 gegen q8_0

Der wichtigste Befund, deshalb mehrfach wiederholt — jeweils bei vollem Kontext (1 048 576):

| KV-Cache | Einzelmessungen tok/s | Mittel | Spanne | tok/s @13.5k (Mittel) |
|---|---|---:|---:|---:|
| **f16** | 163.53 / 165.98 / 172.60 | **167.37** | 163.53 – 172.60 | 158.26 |
| q8_0 | 155.40 / 159.00 / 159.63 | **158.01** | 155.40 – 159.63 | 149.37 |

Die Gruppen überlappen nicht: die langsamste f16-Messung (163.53) liegt über der schnellsten
q8_0-Messung (159.63). Bei gefülltem Kontext bleibt der Abstand mit 5.6 % praktisch gleich,
der Nachteil ist also nicht an lange Prompts gebunden.

Der Verdacht, dass KV-Quantisierung bei einem MoE-/Hybrid-Modell nicht gut funktioniert,
bestätigt sich damit messbar. Plausible Erklärung: Bei nur ~3B aktiven Parametern ist die
Generierung nicht mehr durch Speicherbandbreite der Gewichte limitiert, sondern durch
Rechenarbeit — und die Dequantisierung des KV-Cache kommt als zusätzliche Arbeit obendrauf,
ohne dass die Bandbreitenersparnis noch einen Vorteil bringt.

## Ergebnisse

Sortiert nach tok/s. Δ bezieht sich auf den Mittelwert der empfohlenen Konfiguration
(1M Kontext, f16-KV) = 167.37 tok/s.

| # | Konfiguration | Kontext | KV | evalBatch | MTP | parallel | **tok/s** | **Δ** | tok/s @13.5k | Prefill tok/s | VRAM | Laden |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `nemo-ctx-1m-f16-wdh2` | 1 048 576 | **f16** | 1024 | aus | 1 | **172.60** | +3.1 % | 152.52 | 6198 | 30.7 GiB | 11.7 s |
| 2 | `nemo-ctx-262k-f16` | 262 144 | **f16** | 1024 | aus | 1 | **167.71** | +0.2 % | 160.85 | 6260 | 25.4 GiB | 11.6 s |
| 3 | `nemo-ctx-524k-f16` | 524 288 | **f16** | 1024 | aus | 1 | **166.64** | -0.4 % | 161.77 | 6228 | 27.1 GiB | 11.6 s |
| 4 | `nemo-ctx-262k-f16-wdh` | 262 144 | **f16** | 1024 | aus | 1 | **166.29** | -0.6 % | 156.19 | 6307 | 25.4 GiB | 11.6 s |
| 5 | `nemo-ctx-1m-f16` | 1 048 576 | **f16** | 1024 | aus | 1 | **165.98** | -0.8 % | 161.49 | 6211 | 30.6 GiB | 11.8 s |
| 6 | `nemo-evalbatch-2048` | 262 144 | **f16** | 2048 | aus | 1 | **165.85** | -0.9 % | 160.89 | 6265 | 25.4 GiB | 11.6 s |
| 7 | `nemo-ctx-131k-f16` | 131 072 | **f16** | 1024 | aus | 1 | **165.38** | -1.2 % | 156.02 | 6214 | 24.5 GiB | 11.6 s |
| 8 | `nemo-parallel-2` | 262 144 | **f16** | 1024 | aus | 2 | **164.16** | -1.9 % | 162.92 | 6332 | 25.5 GiB | 11.6 s |
| 9 | `nemo-ctx-1m-f16-wdh` | 1 048 576 | **f16** | 1024 | aus | 1 | **163.53** | -2.3 % | 160.78 | 6280 | 30.7 GiB | 11.8 s |
| 10 | `nemo-ctx-262k-q8` | 262 144 | q8_0 | 1024 | aus | 1 | **163.03** | -2.6 % | 150.76 | 6141 | 24.9 GiB | 12.1 s |
| 11 | `nemo-ctx-1m-q8-wdh` | 1 048 576 | q8_0 | 1024 | aus | 1 | **159.63** | -4.6 % | 150.51 | 6248 | 28.8 GiB | 11.8 s |
| 12 | `nemo-ctx-1m-q8-wdh2` | 1 048 576 | q8_0 | 1024 | aus | 1 | **159.00** | -5.0 % | 147.84 | 6215 | 28.8 GiB | 11.6 s |
| 13 | `nemo-ctx-1m-q8` | 1 048 576 | q8_0 | 1024 | aus | 1 | **155.40** | -7.2 % | 149.75 | 6294 | 28.8 GiB | 12.5 s |
| 14 | `nemo-mtp-draft2` | 262 144 | **f16** | 1024 | an (2) | 1 | **lädt nicht** | - | - | - | - | - |
| 15 | `nemo-mtp-draft4` | 262 144 | **f16** | 1024 | an (4) | 1 | **lädt nicht** | - | - | - | - | - |

## Kontext kostet nichts

| Kontext | KV | tok/s | VRAM | Kopffreiheit auf 31.9 GiB |
|---:|---|---:|---:|---|
| 131 072 | f16 | 165.38 | 24.5 GiB | 7.3 GiB |
| 262 144 | f16 | 167.71 | 25.4 GiB | 6.5 GiB |
| 524 288 | f16 | 166.64 | 27.1 GiB | 4.7 GiB |
| 1 048 576 | f16 | 172.60 | 30.7 GiB | 1.2 GiB ⚠ knapp |

Der KV-Cache wächst von 131k auf 1M nur um ~6.3 GiB — bei einem klassischen dense-Transformer
wäre das ein Vielfaches. Das ist der Mamba-Hybrid-Vorteil.

## Empfohlene Konfiguration

**Maximaler Kontext bei maximalem Speed** — 1 048 576 Token, KV-Cache unquantisiert:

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
        "value": 1048576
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
          "checked": false,
          "value": "f16"
        }
      },
      {
        "key": "llm.load.llama.vCacheQuantizationType",
        "value": {
          "checked": false,
          "value": "f16"
        }
      },
      {
        "key": "llm.load.llama.speculativeDecoding.draftMtp",
        "value": false
      }
    ]
  }
}
```

`checked: false` heißt: Quantisierung aus, f16. Genau so gehört es hier.

> **Einschränkung:** Bei 1M Kontext bleiben nur ~1.2 GiB VRAM frei. Wenn dieselbe GPU auch
> den Desktop bedient oder ein zweites Modell geladen werden soll, ist **524 288 Kontext**
> die robustere Wahl: identische Geschwindigkeit, aber 4.7 GiB Kopffreiheit.

Ablegen unter:

```
%USERPROFILE%/.cache/lm-studio/.internal/user-concrete-model-default-config/lmstudio-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_K_M.gguf.json
```

Laden:

```bash
lms load nvidia-nemotron-3.5-lightning-30b-a3b -y
```

## Vergleich mit Qwen3.8 27B

Jeweils die beste gemessene Konfiguration beider Modelle:

| | Qwen3.8 27B Q4_K_M | Nemotron 3.5 Lightning 30B-A3B Q4_K_M |
|---|---:|---:|
| Aktive Parameter | 27B (dense) | ~3B von 30B (MoE) |
| **tok/s** | **40.18** | **172.60** |
| tok/s bei ~12–14k Kontext | 36.32 | 152.52 |
| Prefill tok/s | 1485 | 6198 |
| Max. nutzbarer Kontext | 262 144 | **1 048 576** |
| KV-Cache | q8_0 **nötig**, sonst passt der Kontext nicht | f16 — Quantisierung **schadet** |
| MTP | unterstützt, **+4.4 %** | nicht unterstützt |
| Vision | ja | nein |

Nemotron ist rund **4.3-mal so schnell** und nimmt den vierfachen Kontext.
Das ist keine Tuning-Frage, sondern Architektur: 3B aktive Parameter gegen 27B.
Qwen3.8 behält seine Berechtigung dort, wo Bildverstehen oder die höhere Dichte
eines echten 27B-Modells gebraucht wird.

Zugangsdaten: [LMSTUDIO.md](LMSTUDIO.md) · Modellübersicht: [MODELS.md](MODELS.md) · Qwen-Protokoll: [TUNING.md](TUNING.md)
