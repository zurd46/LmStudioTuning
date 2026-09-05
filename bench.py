"""Benchmark-Harness fuer LM Studio.

Misst tok/s (Generierung), Time-to-First-Token und Prefill-Durchsatz ueber den
nativen /api/v0-Endpoint, der pro Antwort echte Statistiken zurueckliefert.
"""
import json, os, sys, time, urllib.request

HOST = os.environ.get("LMS_HOST", "http://localhost:1234")
KEY = os.environ.get("LMSTUDIO_API_KEY", "***REMOVED***")

def _post(path, payload, timeout=1800):
    req = urllib.request.Request(
        HOST + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.load(r)
    return body, time.time() - t0

def run(model, prompt, max_tokens=256, temperature=0.0, extra=None, timeout=1800):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if extra:
        payload.update(extra)
    body, wall = _post("/api/v0/chat/completions", payload, timeout=timeout)
    st = body.get("stats", {}) or {}
    us = body.get("usage", {}) or {}
    return {
        "tok_s": st.get("tokens_per_second"),
        "ttft_s": st.get("time_to_first_token"),
        "gen_time_s": st.get("generation_time"),
        "stop": st.get("stop_reason"),
        "prompt_tokens": us.get("prompt_tokens"),
        "completion_tokens": us.get("completion_tokens"),
        "wall_s": round(wall, 2),
    }

def loaded():
    req = urllib.request.Request(HOST + "/api/v0/models",
                                 headers={"Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    return [m for m in d["data"] if m.get("state") == "loaded"]

FILLER = ("Die Analyse verteilter Systeme erfordert praezise Messungen. "
          "Jede Komponente traegt zur Gesamtlatenz bei. ")

def prompt_of_tokens(n_tokens):
    """Grober Fuellprompt: ~1 Token je 3.2 Zeichen bei deutschem Text."""
    return (FILLER * max(1, int(n_tokens / 25)))[: int(n_tokens * 3.2)]

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen/qwen3.8-27b"
    print(json.dumps(run(model, "Sag nur: OK", max_tokens=16), indent=2))
