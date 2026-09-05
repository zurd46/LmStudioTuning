# LM Studio Server

Zugangsdaten für den per ngrok exponierten LM Studio Server (OpenAI-kompatible API).

## Verbindung

| Feld | Wert |
|---|---|
| Base URL | `https://lokalai.ngrok.dev/v1` |
| API Key | `***REMOVED***` |
| API-Format | OpenAI-kompatibel (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) |

## Umgebungsvariablen

```bash
export OPENAI_BASE_URL="https://lokalai.ngrok.dev/v1"
export OPENAI_API_KEY="***REMOVED***"
```

PowerShell:

```powershell
$env:OPENAI_BASE_URL = "https://lokalai.ngrok.dev/v1"
$env:OPENAI_API_KEY  = "***REMOVED***"
```

## Schnelltest

Modelle auflisten:

```bash
curl https://lokalai.ngrok.dev/v1/models \
  -H "Authorization: Bearer ***REMOVED***"
```

Chat-Completion:

```bash
curl https://lokalai.ngrok.dev/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ***REMOVED***" \
  -d '{
    "model": "qwen/qwen3.8-27b",
    "messages": [{"role": "user", "content": "Hallo!"}]
  }'
```

## Python (openai SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://lokalai.ngrok.dev/v1",
    api_key="***REMOVED***",
)

resp = client.chat.completions.create(
    model="qwen/qwen3.8-27b",
    messages=[{"role": "user", "content": "Hallo!"}],
)
print(resp.choices[0].message.content)
```

## Hinweise

- Der Key steht hier im Klartext. Diese Datei nicht in ein öffentliches Repo committen – ggf. in `.gitignore` aufnehmen oder auf `.env` umstellen.
- Verfügbare Modelle: siehe [MODELS.md](MODELS.md). Aktuell geladen ist `qwen/qwen3.8-27b`; nicht geladene Modelle startet LM Studio beim ersten Request automatisch (JIT).
- ngrok-Tunnel muss laufen, sonst ist die URL nicht erreichbar.
