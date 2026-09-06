# Verfügbare Modelle

Abgefragt am 2026-08-20 von `https://lokalai.ngrok.dev` (LM Studio).
Quellen: `GET /v1/models` (OpenAI-kompatibel) und `GET /api/v0/models` (LM Studio REST API, liefert Details).

Stand 2026-09-05 ergänzt: `glm-4.7-flash-q4km` (getunt, siehe
[TUNING-GLM.md](TUNING-GLM.md)). Stand 2026-09-04 ergänzt: `qwen3.8-flash-next`
und `deepseek-v4-flash-0731`.

## Chat- / Completion-Modelle

| Model-ID | Typ | Publisher | Architektur | Quant | Max. Kontext | Tools | Status |
|---|---|---|---|---|---|---|---|
| `glm-4.7-flash-q4km` | llm | tuning | deepseek2 | Q4_K_M | 202 752 | ✅ | **getunt, 134–138 tok/s** |
| `qwen3.8-flash-next` | vlm | lmstudio-community | qwen4exp | Q4_K_M | 262 144 | ✅ | getunt |
| `deepseek-v4-flash-0731` | llm | unsloth | deepseek4 | UD-Q2_K_XL | – | ✅ | not-loaded |
| `qwen3.8-27b-q4km` | vlm | tuning | qwen35 | Q4_K_M | 262 144 | ✅ | getunt |
| `qwen/qwen3.8-27b` | vlm | qwen | qwen35 | Q6_K, Q4_K_M | 262 144 | ✅ | not-loaded |
| `qwen3.8-27b-heretic-abliterated-uncensored` | vlm | 0bserverx | qwen35 | Q4_K_M | 262 144 | ✅ | not-loaded |
| `nvidia-nemotron-3.5-lightning-30b-a3b` | llm | lmstudio-community | nemotron_h_moe | Q4_K_M | 1 048 576 | ✅ | not-loaded |
| `meta/muse-glimmer` | vlm | meta | muse-glimmer | – | 131 072 | – | not-loaded |
| `laguna-xs-2.1` | llm | lmstudio-community | laguna | Q4_K_M | 262 144 | – | not-loaded |
| `qwen3-coder-30b-a3b-instruct` | llm | lmstudio-community | qwen3moe | Q6_K | 262 144 | ✅ | not-loaded |
| `north-mini-code-1.0` | llm | unsloth | cohere2moe | Q6_K_XL | 500 000 | – | not-loaded |
| `qwen-agentworld-35b-a3b` | llm | unsloth | qwen35moe | Q4_K_M | 262 144 | ✅ | not-loaded |

## Embedding-Modelle

| Model-ID | Publisher | Architektur | Quant | Max. Kontext | Status |
|---|---|---|---|---|---|
| `text-embedding-qwen3-embedding-0.6b` | Gideon531 | qwen3 | Q8_0 | 32 768 | not-loaded |
| `text-embedding-nomic-embed-text-v1.5` | nomic-ai | nomic-bert | Q4_K_M | 2 048 | not-loaded |

## Legende

- **Typ** — `llm` = reines Textmodell, `vlm` = Vision-Language (Bild-Input möglich), `embeddings` = nur für `/v1/embeddings`.
- **Tools** — `capabilities: ["tool_use"]`, d. h. Function/Tool-Calling wird unterstützt.
- **Status** — `loaded` = im RAM/VRAM aktiv; `not-loaded` lädt LM Studio bei Bedarf per JIT beim ersten Request (erster Aufruf dauert dann länger).
- **Quant** — lokal vorhandene Quantisierungen. Die API meldet pro Modell nur die aktuell ausgewählte/geladene Variante; weitere heruntergeladene Quants tauchen in `/v1/models` nicht auf.
- **Max. Kontext** — obere Grenze des Modells. Die tatsächlich aktive Länge steht bei geladenen Modellen unter `loaded_context_length` und kann kleiner sein.

## Auswahlhilfe

| Zweck | Empfehlung |
|---|---|
| **Schnellster Allrounder** | `glm-4.7-flash-q4km` — 30B-A3B MoE, **134–138 tok/s bei vollen 202 752 Token** Kontext, 28,9 GiB VRAM |
| Höchste Fähigkeit, Geschwindigkeit zweitrangig | `qwen3.8-flash-next` — 512x56B MoE, getunt auf **17,2 tok/s** (Auslieferungszustand 5,5) |
| Allrounder mit Bild-Input | `qwen3.8-27b-q4km` — getunte Q4_K_M mit 262k Kontext und MTP, ~40 tok/s |
| Gleiches Modell in höchster Qualität | `qwen/qwen3.8-27b` als Q6_K — aber nur ~21 tok/s und 21.8 GiB VRAM |
| Coding | `qwen3-coder-30b-a3b-instruct` (Q6_K, Tool-Use) bzw. `north-mini-code-1.0` für sehr lange Kontexte (500k) |
| Agenten / Tool-Chains | `qwen-agentworld-35b-a3b` oder `nvidia-nemotron-3.5-lightning-30b-a3b` |
| Extrem langer Kontext | `nvidia-nemotron-3.5-lightning-30b-a3b` (1 048 576 Token) |
| Bild-Input | `qwen/qwen3.8-27b`, `meta/muse-glimmer`, `qwen3.8-27b-heretic-abliterated-uncensored` |
| Ohne Content-Filter | `qwen3.8-27b-heretic-abliterated-uncensored` |
| RAG / Embeddings | `text-embedding-qwen3-embedding-0.6b` (32k Kontext, stärker) oder `text-embedding-nomic-embed-text-v1.5` (leichtgewichtig) |

## Quant-Varianten

### GLM-4.7-Flash: Q4_K_M statt Q6_K

Bei diesem Modell ist die Quantisierung **kein Qualitäts-, sondern ein
Kontextthema**. Q6_K (22,9 GiB) und ein f16-KV-Cache für 202 752 Token
(10,9 GiB) passen zusammen nicht in die 32,6 GB der Karte; der Durchsatz bricht
dann von ~130 auf **24 tok/s** ein. Q4_K_M (16,9 GiB) schafft genau den
fehlenden Platz.

| Quant | Größe | voller Kontext | tok/s |
|---|---|---|---|
| **Q4_K_M** | 16,9 GiB | ✅ 202 752 | **134–138** — gesetzt |
| Q6_K | 22,9 GiB | ❌ über der VRAM-Klippe | 24 (bzw. 131 bei nur 32k) |

Q6_K ist deshalb aus dem Index genommen. Die Dateien liegen unberührt unter
`C:\llmmodelle-nvme\lmstudio-community\GLM-4.7-Flash-GGUF\` und
`D:\_ungenutzt\GLM-4.7-Flash-GGUF-unsloth\` (zusammen 47,6 GB). Begründung und
Messwerte in [TUNING-GLM.md](TUNING-GLM.md).

### qwen/qwen3.8-27b

Davon liegen lokal **zwei Quantisierungen** vor:

| Quant | Größenordnung | Wann |
|---|---|---|
| Q6_K | 22.43 GB, höchste Qualität | ~21 tok/s, 21.8 GiB VRAM |
| Q4_K_M | 16.81 GB, ~25 % kleiner | ~40 tok/s, lässt 262k Kontext in 32 GB VRAM zu — **empfohlen** |

Die HTTP-API zeigt immer nur die gerade aktive Variante. Zum Wechseln:

- **In LM Studio**: gewünschte Variante im Model-Loader auswählen und laden — die ID bleibt `qwen/qwen3.8-27b`, kein Client-Code muss geändert werden.
- **Per CLI**: geht **nicht**. `lms load` akzeptiert keine Varianten-Keys — weder `@q4_k_m` noch den vollen Pfad; es lädt immer die in der GUI gewählte Variante. Deshalb wurde die Q4_K_M-Datei per Hardlink als eigenes Modell `qwen3.8-27b-q4km` importiert, das direkt und skriptbar ansprechbar ist (Details in [TUNING.md](TUNING.md)).

## Liste selbst aktualisieren

Kurzform (nur IDs):

```bash
curl -s https://lokalai.ngrok.dev/v1/models \
  -H "Authorization: Bearer $OPENAI_API_KEY" | jq -r '.data[].id'
```

Details (Typ, Quant, Kontext, Status):

```bash
curl -s https://lokalai.ngrok.dev/api/v0/models \
  -H "Authorization: Bearer $OPENAI_API_KEY" | jq
```

Zugangsdaten siehe [LMSTUDIO.md](LMSTUDIO.md).
