# zvllm - Qwen3.8-27B-NVFP4 als OpenAI-Endpunkt

Der Container **`zvllm`** ist die Inferenz-Engine: er laedt das Modell und
serviert die OpenAI-kompatible API. Ausgelegt auf die RTX PRO 4500 Blackwell
(32 GB, sm_120).

## Bedienung

```bash
docker compose up -d          # starten
docker compose logs -f zvllm  # Log ansehen
docker compose down           # stoppen
docker compose up -d --force-recreate   # nach Aenderung an .env
docker logs -f zvllm          # geht auch ausserhalb dieses Verzeichnisses
```

Der erste Start laedt **22,6 GB** Gewichte in das Volume `vllm_hf-cache` -
das dauerte hier rund 6 Minuten und ist einmalig. Jeder weitere Start braucht
etwa 3 Minuten fuer torch.compile, Warmup und FlashInfer-Autotuning; diese
Caches liegen ebenfalls im Volume.

Waehrend die Gewichte laden, schreibt vLLM **keine** Logzeilen - der
HF-Downloader nutzt einen Fortschrittsbalken, der ohne angehaengtes Terminal
nicht in `docker logs` auftaucht. Der echte Fortschritt:

```bash
docker exec zvllm du -sh /root/.cache/huggingface
```

## Endpunkt

| | |
|---|---|
| Lokal | `http://localhost:8000/v1` |
| Im LAN | `http://192.168.0.14:8000/v1` |
| Modellname | `qwen3.8-27b` |
| API-Key | siehe `VLLM_API_KEY` in `.env` |

Test: `./test-endpoint.sh` bzw. `./test-endpoint.sh 192.168.0.14`

## Thinking-Modus

Thinking ist bei Qwen3.8 standardmaessig an. Der Denkprozess kommt getrennt
zurueck im Feld **`reasoning`** (nicht `reasoning_content`, wie bei aelteren
vLLM-Versionen), gezaehlt unter
`usage.completion_tokens_details.reasoning_tokens`. `content` enthaelt nur die
eigentliche Antwort.

Praktische Folge: **`max_tokens` grosszuegig setzen.** Das Reasoning zaehlt in
die Ausgabe hinein - bei `max_tokens=600` gingen im Test 557 Tokens ins Denken
und die Antwort brach mit `finish_reason: "length"` ab. Fuer normale Chats
sind 2000+ sinnvoll.

Pro Request abschalten:

```json
{"chat_template_kwargs": {"enable_thinking": false}}
```

Empfohlene Sampling-Werte laut Qwen:

| | temperature | top_p | top_k | presence_penalty |
|---|---|---|---|---|
| Thinking (default) | 1.0 | 0.95 | 20 | 0.0 |
| Ohne Thinking | 0.7 | 0.80 | 20 | 1.5 |

## Tool-Calling

Aktiv ueber `--enable-auto-tool-choice --tool-call-parser=qwen3_xml`.
Getestet: `tools` + `tool_choice: auto` liefert `finish_reason: "tool_calls"`
und ein strukturiertes `tool_calls`-Feld.

## Beispiel

Von einem anderen Rechner im Netz:

```python
from openai import OpenAI
client = OpenAI(base_url="http://192.168.0.14:8000/v1", api_key="<VLLM_API_KEY>")
r = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Hallo"}],
    temperature=1.0, top_p=0.95,
    max_tokens=2000,          # Thinking braucht Platz
)
print(r.choices[0].message.reasoning)   # Denkprozess
print(r.choices[0].message.content)     # Antwort
```

## Das Modell

Dense 27B, nativ multimodal (Bild und Video), 64 Layer im Muster
`3x Gated DeltaNet -> 1x Gated Attention`. Mixed precision: die FFN-Gewichte
sind NVFP4, Attention und `lm_head` sind FP8. Deshalb belegt es 21,3 GiB statt
der ~14 GB, die reines 4-Bit ergaebe.

vLLM 0.28.0 nutzt dafuer auf dieser Karte: `FlashInferCutlassNvFp4LinearKernel`
(NVFP4-GEMM), `CutlassFP8ScaledMMLinearKernel` (FP8), Triton/FLA fuer die
DeltaNet-Layer und FlashInfer als Attention-Backend.

Nativer Kontext waeren 262144 Token. In der `.env` stehen 65536, weil nach den
Gewichten nur ca. 5 GB fuer den KV-Cache bleiben.

## Speicher

Gemessen beim Start:

| | |
|---|---|
| Gewichte | 21,34 GiB |
| CUDA-Graphs | 0,43 GiB |
| KV-Cache | 5,07 GiB = 143.360 Token |
| Parallelitaet bei 65536 Token/Request | 2,19x |
| GPU gesamt | 30,0 von 32,6 GB |

Bei `KV cache is insufficient` oder CUDA-OOM in dieser Reihenfolge nachgeben:

1. `MAX_MODEL_LEN` senken (32768, dann 16384)
2. `MAX_NUM_SEQS` senken (4, dann 2)
3. `GPU_MEM_UTIL` **senken** auf 0.90

`MAX_NUM_SEQS` ist hier wichtiger als bei ueblichen Transformern: die
DeltaNet-Zustaende kosten rund 75 MB **pro paralleler Sequenz**, unabhaengig
von der Sequenzlaenge.

Umgekehrt, wenn Luft bleibt: `MAX_MODEL_LEN` erhoehen. vLLM meldet beim Start,
dass `--gpu-memory-utilization=0.92` wegen des CUDA-Graph-Profilings effektiv
wie 0.9065 wirkt; `0.9335` gaebe den KV-Cache zurueck, den 0.92 frueher hatte.

## Sicherheit

Der Port ist auf `0.0.0.0` veroeffentlicht, also fuer jeden im LAN erreichbar.
Der API-Key ist der einzige Schutz - vLLM hat keine Nutzerverwaltung und kein
TLS. Nicht ins offene Internet portforwarden.

Geprueft: ohne `Authorization`-Header antwortet `/v1/models` mit HTTP 401.
`/health` ist absichtlich unauthentifiziert.

## Zusammenspiel mit LM Studio

Beide belegen dieselbe GPU. Solange `zvllm` laeuft, darf LM Studio kein Modell
geladen haben - sonst scheitert der naechste vLLM-Start am VRAM.
