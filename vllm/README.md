# zvllm - Qwen3.8-27B-NVFP4 als OpenAI-Endpunkt

Der Container **`zvllm`** ist die Inferenz-Engine: er laedt das Modell und
serviert die OpenAI-kompatible API. Ausgelegt auf die RTX PRO 4500 Blackwell
(32 GB, sm_120).

## Bedienung

```bash
docker compose up -d        # starten
docker compose logs -f zvllm   # Ladefortschritt ansehen
docker exec -it zvllm bash     # in die Engine hinein
docker compose down         # stoppen
docker compose up -d --force-recreate   # nach Aenderung an .env
```

Der erste Start laedt **22,6 GB** Gewichte von Hugging Face in das Volume
`vllm_hf-cache`. Das dauert und ist einmalig; danach startet der Container in
wenigen Minuten. Fortschritt: `docker compose logs -f`.

## Endpunkt

| | |
|---|---|
| Lokal | `http://localhost:8000/v1` |
| Im LAN | `http://192.168.0.14:8000/v1` |
| Modellname | `qwen3.8-27b` |
| API-Key | siehe `VLLM_API_KEY` in `.env` |

Test: `./test-endpoint.sh` bzw. `./test-endpoint.sh 192.168.0.14`

Beispiel von einem anderen Rechner im Netz:

```python
from openai import OpenAI
client = OpenAI(base_url="http://192.168.0.14:8000/v1", api_key="<VLLM_API_KEY>")
r = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Hallo"}],
    temperature=1.0, top_p=0.95,          # Thinking-Mode-Empfehlung von Qwen
)
```

## Das Modell

Dense 27B, nativ multimodal (Bild + Video), 64 Layer im Muster
`3x Gated DeltaNet -> 1x Gated Attention`. Mixed precision: die FFN-Gewichte
sind NVFP4, Attention und `lm_head` sind FP8. Deshalb sind es 22,6 GB statt
der ~14 GB, die reines 4-Bit ergaeben.

Nativer Kontext waeren 262144 Token. Hier stehen 65536 in der `.env`, weil bei
32 GB VRAM nach den Gewichten nur ca. 6-7 GB fuer KV-Cache und Zustaende
bleiben.

## Speicher-Stellschrauben

Wenn beim Start `KV cache is insufficient` oder ein CUDA-OOM kommt, in dieser
Reihenfolge nachgeben:

1. `MAX_MODEL_LEN` senken (32768, dann 16384)
2. `MAX_NUM_SEQS` senken (4, dann 2)
3. `GPU_MEM_UTIL` **senken** auf 0.90 - hilft gegen OOM waehrend des Ladens,
   verkleinert aber den KV-Cache

`MAX_NUM_SEQS` ist hier wichtiger als bei ueblichen Transformern: die
DeltaNet-Zustaende kosten rund 75 MB **pro paralleler Sequenz**, unabhaengig
von der Sequenzlaenge. 64 parallele Slots waeren allein ~5 GB.

Umgekehrt, wenn Luft bleibt (`docker compose logs | grep -i "KV cache"`):
`MAX_MODEL_LEN` auf 131072 hochziehen.

## Sicherheit

Der Port ist auf `0.0.0.0` veroeffentlicht, also fuer jeden im LAN erreichbar.
Der API-Key ist der einzige Schutz - vLLM hat keine Nutzerverwaltung und kein
TLS. Nicht ins offene Internet portforwarden.
