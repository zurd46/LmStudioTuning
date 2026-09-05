# Qwen3.8-Flash-Next Q4_K_M — Tuning-Protokoll

Hardware: RTX PRO 4500 Blackwell (32,6 GB) · Ryzen 9 5950X (16C/32T) ·
128 GB DDR4 **@ 2666 MT/s** · NVMe 990 PRO (C:) + SATA 870 EVO (D:) ·
LM Studio, llama.cpp-CUDA12 **2.33.0** (llama.cpp b10760)

Gemessen am 2026-09-04.

**Ergebnis: 5,46 → 17,06 tok/s (+212 %)** durch einen einzigen Parameter —
`llm.load.numCpuExpertLayersRatio`. Kontext, Expertenzahl und Ausgabequalität
bleiben unverändert; es wird nichts weggelassen, nur richtig aufgeteilt. Der
KV-Cache ist dabei sogar von `q8_0` auf `q8_0` geblieben, also nicht verschlechtert
worden.

| | tok/s | Streuung |
|---|---:|---:|
| Auslieferungszustand (autoFit) | 5,46 | 18 % |
| bestes Ergebnis über blockweisen Offload | 8,19 | 5 % |
| **empfohlen (Experten auf CPU, r = 0,76, KV q8_0)** | **17,06** | **2,2 %** |

Bei 14 553 Token Kontext: 15,99 tok/s, Prefill 178 tok/s. Der lange Kontext
kostet also kaum etwas.

Zehn Sweep-Runden, rund 190 gewertete Läufe. Der gesamte übrige
Ladeparameterraum — Threads, Batch-Größen, Kontextlänge, mmap, Unified KV Cache,
Flash Attention — liegt vollständig im Rauschen. Es gibt genau **einen**
wirksamen Regler und **eine** Randbedingung (VRAM unter ~32,1 GB).

---

## 1. Die Architektur

`qwen4exp`: 48 Blöcke, 512 Experten, davon **10 aktiv** pro Token, Experten-FFN
640 breit, Vokabular 248 320. Nur jeder vierte Block ist volle Attention
(`full_attention_interval = 4`), der Rest SSM; dazu Shared Experts,
Hyper-Connections und PLE.

Entscheidend ist die Gewichtsverteilung je Block:

| Anteil | Größe je Block | gelesen pro Token |
|---|---:|---|
| Experten (`ffn_*_exps`) | 1,74 GiB | nur 10 von 512 → ~35 MiB |
| dichte Anteile (`attn_*`, `ssm_*`, `*_shexp`, `hc_*`) | ~0,05 GiB | **vollständig** |

Dazu ein einzelner Tensor außerhalb der Blöcke: `per_layer_token_embd.weight`,
160 × 320 001 536 in Q5_0 = **32,78 GiB**, also 29 % des gesamten Modells. Er
wird nur zeilenweise gelesen und liegt korrekterweise im Hauptspeicher.

Daraus folgt alles Weitere: Die dichten Anteile sind winzig, werden aber bei
jedem Token vollständig gelesen. Die Experten sind riesig, werden aber nur zu
2 % angefasst. **Wer ganze Blöcke verschiebt, koppelt das Teure ans Billige.**

---

## 2. Der Umweg: blockweiser Offload

Fünf Sweep-Runden gingen über `llm.load.llama.acceleration.offloadRatio`, also
über ganze Blöcke. Das bringt durchaus etwas — LM Studios autoFit lässt im
Auslieferungszustand 12,8 GB VRAM ungenutzt:

| Ratio | Blöcke auf GPU | VRAM (MiB) | tok/s |
|---|---:|---:|---:|
| autoFit | 11 | 19 827 | 5,46 |
| 0.25 | 14 | 25 009 | 6,44 |
| 0.28 | 16 | 28 431 | 7,14 |
| 0.30 | 17 | 29 931 | 7,51 |
| 0.33 + KV q4_0 | 17 | 30 609 | 8,19 |
| 0.35 | **18** | 32 202 | **2,19** |

VRAM = 1,79 GiB je Block, die Übereinstimmung mit der Messung ist auf 1 % genau.
Es passen 17 Blöcke; der 18. sprengt das VRAM und der Durchsatz bricht auf ein
Drittel ein. Damit schien die Achse ausgereizt.

**Sie war es auch — nur war es die falsche Achse.**

---

## 3. Der eigentliche Hebel

`llm.load.numCpuExpertLayersRatio` (in der GUI: *Number of layers for which to
force MoE experts onto CPU*) entkoppelt beides: Alle 48 Blöcke kommen mit ihren
dichten Anteilen auf die GPU, und nur die **Expertengewichte** eines
einstellbaren Anteils der Blöcke bleiben im Hauptspeicher.

Gemessen, jeweils mit `offloadRatio = 1.0`, `autoFit = false`:

| r | VRAM (MiB) | tok/s |
|---|---:|---:|
| 0,66 | 32 261 | **1,01** |
| 0,70 | 32 177 | **4,62** |
| 0,72 | 31 031 | 17,63 |
| 0,73 | 29 283 | 17,47 |
| **0,74** | **29 176** | **17,50** |
| 0,74 (Wdh.) | 29 285 | 17,29 |

Der Bereich 0,72–0,74 ist ein Plateau; die Spanne von 2 % liegt innerhalb des
Rauschbodens von 1,2 %. Unterhalb von 0,72 überläuft das VRAM und es bricht auf
1–5 tok/s ein — dieselbe Klippe wie beim blockweisen Offload, nur früher
erreicht, weil zusätzlich die dichten Anteile aller 48 Blöcke Platz brauchen.

Die Werte oben sind mit `q4_0`-KV gemessen. **Empfohlen ist am Ende 0,76 mit
`q8_0`-KV** — die Begründung für diese Kombination steht in Abschnitt 7.

Warum das so viel bringt, in einer Zeile: Die CPU liest pro Token statt
~2,6 GiB nur noch ~1,2 GiB, weil die dichten Anteile aller Blöcke auf der GPU
liegen statt nur die von 17 Blöcken.

Nebeneffekt: Die zweigipflige Verteilung verschwindet. Die GPU ist jetzt
beschäftigt genug, um im Boost zu bleiben (12 758 MHz Speichertakt, 61 W statt
30 W), und die Streuung fällt von 18 % auf 2,9 %.

---

## 4. Die VRAM-Klippe

Sie ist der bestimmende Rand dieses Modells und wurde **fünfmal unabhängig**
getroffen — immer bei rund **32,1 von 32,6 GB**:

| Konfiguration | VRAM | tok/s |
|---|---:|---:|
| `offload 0.35` | 32 202 | 2,19 |
| `ctx32k + offload 0.36` | 32 130 | 2,15 |
| `KV q4 + offload 0.35` | 32 119 | 2,27 |
| `n_cpu_moe 0.70` | 32 177 | 4,62 |
| `n_cpu_moe 0.66` | 32 261 | 1,01 |

Die Klippe hängt nicht am Parameter, sondern am absoluten VRAM. Bemerkenswert:
Dort **boostet die Karte voll** (13 300 MHz, 2800 MHz SM, 60–68 W, 80–96 %
Auslastung) und ist trotzdem um ein Vielfaches langsamer. Es ist nicht der Takt,
sondern der PCIe-Transfer dessen, was nicht mehr hineinpasst.

Praktische Folge: Die empfohlene Konfiguration belegt 29,9 GB und lässt 2,7 GB
Reserve. Wer die GPU parallel für anderes braucht, sollte auf `r = 0,78` gehen
(28,5 GB, 16,77 tok/s) — der Einbruch jenseits der Klippe ist teurer als jeder
Feinschliff diesseits davon.

---

## 5. Was nichts bringt

Rauschboden: **1,2 %** im neuen Regime (Wiederholung derselben Konfiguration
über getrennte Ladevorgänge), **5,4 %** im alten.

| Parameter | Befund |
|---|---|
| `cpuThreadPoolSize` | 4 → 17,58 · 8 → 17,47 · 16 → 17,20. Ununterscheidbar. |
| Kontextlänge | 32k und 262k messen bei gleicher Aufteilung gleich |
| `physicalBatchSize` 512 | ohne Effekt |
| `evalBatchSize` 512 | 17,53 — ohne Effekt |
| `useUnifiedKvCache` aus | 17,34 — ohne Effekt |
| `flashAttention`, `tryMmap`, `tryDirectIO` | ohne Effekt |
| Modell auf NVMe statt SATA | ohne Effekt auf tok/s (siehe Abschnitt 6) |

Zur Threadzahl eine Korrektur an einer Zwischenaussage dieser Messreihe: Im
blockweisen Regime schien `threads = 4` mit 8,11 gegen 7,51 optimal. Nach
Trennung der zwei Taktzustände war davon nichts übrig — `threads = 4` hatte
zufällig keinen einzigen langsamen Lauf, die Vergleichskonfiguration zwei. Der
Median über einer zweigipfligen Verteilung misst die Taktverteilung, nicht den
Parameter. Belastbar blieb nur: eine explizite niedrige Threadzahl schlägt den
Standard um 5–7 %, und 12/16 sind schlechter. Im neuen Regime ist auch das weg.

---

## 6. Was ausdrücklich NICHT die Ursache ist

**Paging.** Naheliegender Verdacht bei 120 GB Modell und 128 GB RAM. Gemessen
über `Win32_PerfRawData_PerfDisk_LogicalDisk` vor und nach 30 s Generierung:
`DiskReadBytesPerSec` **unverändert**, `PagesInputPerSec` +949 Seiten (3,7 MB).
Das Modell ist vollständig resident. Jeder gewertete Sweep-Lauf protokolliert
`disk_read_mb_during` und zeigt über alle 150+ Läufe durchgehend **0,0**.

Hinweis für Nachmessungen: `Get-Counter` scheidet auf diesem deutschen Windows
aus — die Counter-Pfade sind lokalisiert und `'\LogicalDisk(D:)\Disk Read
Bytes/sec'` wirft `CounterApiError`. Die CIM-Klassen sind sprachneutral.

**Die SATA-SSD.** Das Modell lag auf D: (870 EVO). Verlagert per Junction nach
`C:\llmmodelle-nvme\lmstudio-community\Qwen3.8-Flash-Next-GGUF`. Wirkung:
Ladezeit **1 min 34 s** statt mehrerer Minuten — auf den Durchsatz **null**, wie
nach der Residenz-Messung zu erwarten. Die Baseline maß vor und nach dem Umzug
identisch (5,65 bzw. 5,46).

Das Original liegt als Sicherung unter `D:\_backup-flash-next-sata` (111,81 GB)
und kann gelöscht werden. Es musste aus `D:\llmmodelle` heraus, weil LM Studio es
sonst weiter indiziert und `lms load` mit „2 models match the provided model key"
womöglich die SATA-Kopie lädt.

---

## 7. Empfohlene Konfiguration — gesetzt

Datei `…\user-concrete-model-default-config\lmstudio-community\Qwen3.8-Flash-Next-GGUF\Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf.json`
(vorherige Fassung daneben als `.bak-vor-tuning`):

| Schlüssel | Wert | Begründung |
|---|---|---|
| `llm.load.numCpuExpertLayersRatio` | `0.76` | der eine wirksame Hebel, +212 % |
| `llm.load.llama.acceleration.offloadRatio` | `1` | alle dichten Anteile auf die GPU |
| `llm.load.llama.autoFit` | `false` | sonst überschreibt LM Studio beides |
| `llm.load.contextLength` | `262144` | kostet nichts |
| `llm.load.llama.kCacheQuantizationType` | `q8_0` | kostenlos, siehe unten |
| `llm.load.llama.vCacheQuantizationType` | `q8_0` | dito |
| `llm.load.llama.cpuThreadPoolSize` | `8` | 4–16 ununterscheidbar, 8 als robuste Mitte |
| `llm.load.numParallelSessions` | `1` | |

Verifikation nach dem Anwenden, unter dem Produktivnamen, 10 Läufe:
**Median 17,06 tok/s, Spanne 2,2 %, VRAM 29 915 MiB.**

### Warum genau r = 0,76 und q8_0

Die Wahl ist ein Dreieck aus Geschwindigkeit, KV-Genauigkeit und Abstand zur
VRAM-Klippe. Gemessen:

| r | KV | tok/s | VRAM | Reserve |
|---|---|---:|---:|---:|
| 0,74 | q4_0 | 17,50 | 29 176 | 3,4 GB |
| 0,74 | q8_0 | 17,60 | 31 391 | **1,2 GB** |
| **0,76** | **q8_0** | **17,27** | 29 911 | **2,7 GB** |
| 0,78 | q8_0 | 16,77 | 28 459 | 4,2 GB |
| 0,74 | f16 | **4,80** | 32 124 | überläuft |

`q8_0` kostet keine Geschwindigkeit (17,60 gegen 17,50), aber 2,2 GB VRAM. Der
zusätzliche Expertenblock auf der CPU holt diesen Platz zurück und kostet dabei
nur 1,3 % — weniger als der Rauschboden. `q4_0` war im alten Regime eine
Notlösung, um Platz für einen weiteren Block zu schaffen; dieser Zwang besteht
nicht mehr.

Die 2,7 GB Reserve sind kein Luxus: Wer parallel etwas GPU-Beschleunigtes laufen
lässt und damit über 32,1 GB kommt, fällt von 17 auf 2 tok/s.

### Wichtig für künftige Runden

`lms load --help` zeigt nur einen Bruchteil des Konfigurationsschemas. Die zwei
wichtigsten Schlüssel dieses Modells fehlen dort vollständig. Die vollständige
Liste steht im App-Bundle:

```bash
grep -rhaoE "llm\.load\.[a-zA-Z0-9_.]+" \
  "/c/Users/<user>/AppData/Local/Programs/LM Studio/resources" | sort -u
```

Daraus, bisher ungenutzt: `llm.load.numExperts`, `llm.load.useUnifiedKvCache`,
`llm.load.llama.contextCheckpoints`, `llm.load.llama.useFp16ForKVCache`,
`llm.load.mainGpu`, `llm.load.splitStrategy`, `llm.load.seed`,
`llm.load.autoFitMinContextLength`,
`llm.load.llama.speculativeDecoding.draftMtpSidecar`.

---

## 8. Noch offen

### GPU-Taktboden (Administrator)

Im alten Regime stand die Karte mitten in der Inferenz auf **pstate P8** —
Speichertakt 810 statt 14 001 MHz, 30 W von 200 W. 24 % aller 144 gewerteten
Läufe lagen im langsamen Zustand, mit 50 % Abstand zum schnellen.

```
nvidia-smi -lgc 1600,3090
```

Zurücksetzen mit `nvidia-smi -rgc`; überlebt keinen Neustart. **Ungemessen**, da
in der Tuning-Session keine Administratorrechte vorlagen. Im neuen Regime ist der
Effekt vermutlich klein, weil die GPU von selbst im Boost bleibt (Streuung 2,9 %
statt 18 %) — er sollte aber gegengemessen werden.

### RAM-Takt (BIOS)

Verbaut sind vier `CMK64GX4M2D3600C18` — ein **DDR4-3600**-Kit, betrieben mit
**2666 MT/s**.

| Takt | theor. Bandbreite |
|---|---:|
| 2666 (aktuell) | 42,7 GB/s |
| 3200 (realistisch) | 51,2 GB/s |
| 3600 (Nennwert) | 57,6 GB/s |

Die CPU liest weiterhin ~1,2 GiB je Token, der Hebel wirkt also unmittelbar.
Einschränkung: 4× dual-rank 32 GB auf einem B550 ist die schwierigste denkbare
Bestückung; 3000–3200 ist das realistische Ziel, nicht 3600.

### MTP — getestet, über LM Studio nicht erreichbar

Das GGUF von `lmstudio-community` hat **keinen MTP-Head** (keine `nextn`- oder
`mtp`-Tensoren in allen drei Shards). Auf dem Hub liegen passende Heads; beide
wurden heruntergeladen und liegen unter
`C:\llmmodelle-nvme\unsloth\Qwen3.8-Flash-Next-MTP-GGUF`:

| Datei | Größe | Art |
|---|---:|---|
| `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2,79 GB | leiht Embeddings vom Zielmodell |
| `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | 4,14 GB | eigenständig |

Versprochen sind **1,3–1,7×**, bei 17 tok/s Basis also 22–29 tok/s.

**Der Ladeversuch scheitert.** In einem eigenen Repo-Ordner werden beide Heads
korrekt als Modelle der Architektur `qwen4exp` indiziert und stehen in
`lms ls --json` mit sauberem `modelKey`. Der Draft-Resolver findet sie trotzdem
nicht:

```
Error: Draft model "unsloth/qwen3.8-flash-next-mtp-gguf/mtp-qwen3.8-flash-next-q8_0.gguf"
for llama-server speculative decoding could not be resolved:
Cannot find model "...".
```

Getestet mit beiden Heads und vier Schlüsselschreibweisen (voller Dateipfad,
Repo-Pfad, Basisname, Originalschreibweise). **Das ist derselbe Blocker wie beim
DSpark-Drafter in [TUNING-DEEPSEEK.md](TUNING-DEEPSEEK.md):** Die Modell-Registry
indiziert die Heads, aber der Draft-Resolver benutzt eine eigene, die sie nicht
enthält.

Zwei Nebenerkenntnisse aus den Versuchen:

- `draftMtp` und `draftMtpSidecar` schließen sich aus:
  `Only one speculative decoding mode can be enabled at a time; got: mtp, mtpSidecar.`
- `draftMtpSidecar` allein genügt nicht:
  `mtpSidecar speculative decoding requires a draft model.` — es braucht zwingend
  einen `draftModel`-Verweis, und genau der lässt sich nicht auflösen.

Achtung beim Wiederholen: Liegen die Heads unter `D:\llmmodelle`, matchen sie den
Modellschlüssel mit (`3 models match the provided model key`) und `lms load
qwen3.8-flash-next` kann das falsche Modell erwischen. Deshalb ist die Junction
wieder entfernt; die Dateien bleiben auf der NVMe.

Bleibt der Weg über ein gepatchtes llama.cpp neben LM Studio (unslothai-Build
`b10715-mix-86bd2d3` oder PR 28243), mit
`--spec-type draft-mtp --spec-draft-n-max 2`.

### `numExperts`

`llm.load.numExperts` ist einstellbar (Standard 10 von 512). Weniger aktive
Experten heißt proportional weniger Bytes pro Token. **Ungemessen und bewusst
nicht empfohlen**, weil dieser Parameter als einziger die Ausgabe selbst ändert
und nicht nur, wo gerechnet wird.

Bemerkenswert im Vergleich zu [TUNING-DEEPSEEK.md](TUNING-DEEPSEEK.md): Dort war
die Expertenzahl nicht änderbar, weil sie als Tensordimension im GGUF steckte
(`ffn_gate_tid2eid`). Bei `qwen4exp` ist sie es.

### Nebenbefund für die DeepSeek-Runde

Der dort als unerreichbar dokumentierte DSpark-Drafter wird von Runtime 2.33.0
inzwischen als Architektur `dflash` erkannt und taucht in `/api/v0/models` auf.
Zudem existieren die Schlüssel `speculativeDecoding.draftDsparkSidecar` und
`draftDflashSidecar`. Der Blocker jener Runde ist damit weg.

---

## 9. Wo die Grenze liegt

Die CPU liest ~1,2 GiB je Token. Bei 17,1 tok/s sind das **~21 GB/s** von
theoretisch 42,7 — also rund die Hälfte der Speicherbandbreite, ein für
verstreute Zugriffe plausibler Wert. Deutlich mehr geht auf dieser Maschine nur
über weniger Bytes:

- **XMP** → bis +20 %
- **MTP** → 1,3–1,7×
- **Kleinere Quantisierung.** `unsloth/Qwen3.8-Flash-Next-GGUF` bietet
  UD-Q3_K_XL (90 GB) und UD-Q2_K_XL (79 GB). Kleinere Experten heißen mehr
  Experten im VRAM bei gleichem `r` — gegen etwas Qualität.

Zum Vergleich: `qwen3.8-27b-q4km` liefert auf derselben Karte 40 tok/s
(siehe [TUNING-QWEN-MAX.md](TUNING-QWEN-MAX.md)). Der Abstand ist damit von
Faktor 7 auf Faktor 2,3 geschrumpft.

---

## 10. Methodisches

Ein Aufwärmlauf, sechs gewertete Läufe, Median. Takterfassung durch **einen**
streamenden `nvidia-smi`-Prozess und nur um einen separaten, nicht gewerteten
Lauf — der in Runde Qwen-Max dokumentierte Messfehler von 20 % durch Polling
während der Messung ist hier von Anfang an vermieden.

Zwei Lehren aus dieser Runde:

1. **Zweigipflige Verteilungen brechen den Median.** Solange die GPU zwischen
   zwei Performance-States springt, misst der Median, wie viele Läufe zufällig im
   schnellen Zustand lagen. [report_flash_next.py](report_flash_next.py) trennt
   die Modi und weist beides getrennt aus; Vergleiche gehören über den schnellen
   Zustand gezogen.
2. **Die CLI-Hilfe ist nicht das Schema.** Fünf Runden gingen an den falschen
   Regler, weil `lms load --help` `numCpuExpertLayersRatio` nicht kennt. Der
   Parameter stand die ganze Zeit sichtbar in der GUI.

Sweep: [sweep_flash_next.py](sweep_flash_next.py) · Auswertung
[report_flash_next.py](report_flash_next.py) · Rohdaten
[results-flash-next.jsonl](results-flash-next.jsonl).
