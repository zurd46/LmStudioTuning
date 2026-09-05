#!/usr/bin/env bash
# Prueft den OpenAI-Endpunkt. Ohne Argument lokal, sonst gegen die LAN-IP:
#   ./test-endpoint.sh 192.168.0.14
set -euo pipefail
cd "$(dirname "$0")"
source .env
HOST="${1:-localhost}"
BASE="http://${HOST}:${PORT}/v1"

echo "== /health =="
curl -sf "http://${HOST}:${PORT}/health" && echo "  ok"

echo "== /v1/models =="
curl -s "$BASE/models" -H "Authorization: Bearer $VLLM_API_KEY"
echo

echo "== /v1/chat/completions =="
curl -s "$BASE/chat/completions" \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$SERVED_NAME\",
       \"messages\":[{\"role\":\"user\",\"content\":\"Antworte mit genau einem Wort: Funktioniert?\"}],
       \"max_tokens\":64,
       \"temperature\":0.7,\"top_p\":0.8}"
echo
