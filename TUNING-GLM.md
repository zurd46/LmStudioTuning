# GLM-4.7-Flash — Tuning-Protokoll

Hardware: RTX PRO 4500 Blackwell (32,6 GB) · Ryzen 9 5950X (16C/32T) ·
128 GB DDR4 @ 2666 MT/s · Modell auf NVMe 990 PRO (C:) ·
LM Studio, llama.cpp-CUDA12, GGUF konvertiert mit llama.cpp b7779

Gemessen am 2026-09-05. 34 gewertete Konfigurationen, rund 200 Läufe.

**Ergebnis: 137 tok/s bei vollem 202 752-Token-Kontext** — erreicht nicht über
einen Ladeparameter, sondern über den Wechsel der Quantisierung von Q6_K auf
Q4_K_M. Die Ladeparameter selbst bewegen bei diesem Modell nur ±2 %.

| Variante | Kontext | tok/s | VRAM |
|---|---:|---:|---:|
| **Q4_K_M, f16-Cache — gesetzt** | **202 752** | **134–138** | 28 908 |
| Q6_K, bester Wert überhaupt | 32 768 | 131,3 | 26 165 |
| Q6_K, Auslieferungszustand (autoFit) | gekürzt | 129,3 | 31 453 |
| Q6_K bei vollem Kontext | 202 752 | **24–26** | 31 8xx |

Der letzte Wert ist der eigentliche Befund dieser Runde: Auf Q6_K kostet der
volle Kontext **Faktor fünf**, und keine Kombination aus Cache-Quantisierung
und Flash-Attention-Schalter ändert daran etwas.

---

## 1. Warum diese Runde anders liegt als alle vorherigen

In [TUNING-FLASH-NEXT.md](TUNING-FLASH-NEXT.md) ging es um ein 120-GB-Modell auf
einer 32-GB-Karte: Der einzige wirksame Hebel war die Frage, **was** auf der CPU
bleiben muss, und er brachte +212 %. Hier ist die Lage umgekehrt. Das Modell
wiegt in Q6_K 22,9 GiB und passt vollständig ins VRAM. `numCpuExpertLayersRatio`
ist kein Hebel mehr, sondern ein Fehler — jede Expertenschicht auf der CPU
kostet nur.

Entsprechend klein ist der Spielraum. Über **alle** Ladeparameter hinweg liegt
die Spanne zwischen 126 und 131 tok/s, bei einem Rauschboden von 1,1 %. Wer
hier dreistellige Zuwächse sucht, sucht an der falschen Stelle.

Was es stattdessen zu holen gibt, ist **Katastrophenvermeidung**: Es gibt genau
eine Randbedingung, die den Durchsatz um 80 % zerstört, und der volle Kontext
läuft auf Q6_K unweigerlich hinein.

---

## 2. Die Architektur

`glm4_moe_lite`, von llama.cpp als **`deepseek2`** konvertiert.

| | |
|---|---|
| Blöcke | 47, davon Block 0 dicht (`leading_dense_block_count = 1`) |
| Experten | 64, davon **4 aktiv**, FFN-Breite 1536, dazu 1 Shared Expert |
| Attention | **MLA** — `kv_lora_rank` 512, `qk_rope` 64, `q_lora_rank` 768 |
| KV je Block und Token | **576 Werte** (`key_length`), `head_count_kv = 1` |
| Vokabular / Kontext | 154 880 / 202 752 |
| aktive Parameter | ~3 B von 30 B |

**Der KV-Cache ist pro Token winzig, in Summe aber nicht.** MLA speichert nur
den komprimierten Latent — 576 Werte je Block statt 20 × 256. Bei f16 sind das
54 KiB je Token über alle 47 Blöcke:

| Kontext | KV-Cache f16 | q8_0 | q4_0 |
|---:|---:|---:|---:|
| 32 768 | 1 774 MiB | 942 | 530 |
| 131 072 | 7 094 | 3 767 | 2 119 |
| 202 752 | **10 973** | 5 829 | 3 279 |

Die gemessenen VRAM-Differenzen bei 32k bestätigen die Formel auf ~2 % genau:
f16 26 141, q8_0 25 392, q4_0 24 968 MiB — Differenzen von 749 und 424 gegen
gerechnete 832 und 412.

Und genau daraus folgt die Klippe: 23 474 MiB Gewichte plus 10 973 MiB Cache
sind 34 447 MiB. Die Karte hat 32 623.

---

## 3. Spekulatives Decoding — vollständig ausgeschlossen

Das war vor der Messung der aussichtsreichste Hebel und war nach zwei Minuten
erledigt. Das Basismodell `zai-org/GLM-4.7-Flash` hat
`num_nextn_predict_layers = 1`, also einen MTP-Head. Im GGUF ist er nicht
angekommen: [check_gguf.py](check_gguf.py) findet unter den 844 Tensoren keinen
`nextn`- oder `mtp`-Eintrag. Die Konvertierung auf `deepseek2` hat ihn fallen
gelassen.

Beide Wege sind versperrt, und beide Male sagt es LM Studio selbst:

| Weg | Ergebnis |
|---|---|
| `draftMtp` | `Error: MTP speculative decoding requires a GGUF model with a bundled supported MTP head.` |
| `draftSimple` | `Error: simple speculative decoding requires a draft model.` |

Für `draftSimple` bräuchte es ein kleineres Modell mit identischem Vokabular
(154 880). GLM-4.7-Flash ist bereits das kleine Modell seiner Familie.

**Methodisch der Fortschritt gegenüber der Vorrunde:** Dort kostete dieselbe
Frage mehrere Ladeversuche mit vier Schlüsselschreibweisen. Hier war sie durch
einen Blick in den GGUF-Header entschieden, bevor der erste Sweep lief; der
Ladefehler hat den Befund nur bestätigt. Ein GGUF-Header ist in Sekunden
gelesen — das gehört an den Anfang jeder Runde.

---

## 4. Die VRAM-Klippe

Sie ist die bestimmende Randbedingung dieses Modells und liegt bei rund
**31,5 von 32,6 GB** — tiefer als die ~32,1 GB der Flash-Next-Runde, weil die
Compute-Buffer hier größer sind.

Sie ist **messerscharf**:

| Konfiguration | VRAM | tok/s |
|---|---:|---:|
| Q6_K, 131 072 Token, f16 | 31 337 | **129,2** |
| Q6_K, autoFit (Kontext gekürzt) | 31 453 | **129,3** |
| Q6_K, 202 752 Token, f16 | 31 655 | 25,6 |
| Q6_K, 202 752 Token, f16 (Wdh.) | 31 825 | 25,2 |
| Q6_K, 202 752 Token, q8_0 | 31 760 | 23,9 |
| Q6_K, 202 752 Token, q4_0 | 31 788 | 25,0 |

**318 MiB entscheiden über den Faktor fünf.** Der Einbruch wurde viermal
unabhängig reproduziert, mit einer Streuung von 0,6 % innerhalb jedes Laufs —
es ist ein stabiler eigener Betriebszustand, kein Ausreißer. Der Prefill fällt
dabei von ~3 400 auf 185 tok/s, also um Faktor 18; nicht die Rechenleistung
bricht ein, sondern der Transfer über PCIe für das, was nicht mehr hineinpasst.

### Der aufschlussreichste Einzelwert

Bei vollem Kontext belegen f16, q8_0 und q4_0 **dasselbe** VRAM (31 760 bis
31 788 MiB) und laufen alle mit ~24–25 tok/s — obwohl q4_0 rechnerisch 7,7 GB
weniger Cache braucht als f16. Bei 32k unterschieden sich dieselben Varianten
noch sauber und formelkonform.

Drei identische Werte bei drei verschiedenen angeforderten Cache-Größen heißen:
Am oberen Ende läuft die Karte in denselben Überlaufzustand, unabhängig davon,
wie klein der Cache angefordert wird. **Warum q4_0 dort nicht hilft, obwohl die
Rechnung 3,3 statt 11,0 GiB sagt, ist ungeklärt.** Die naheliegende Vermutung —
llama.cpp quantisiert den MLA-Latent-Cache nicht — widerspricht den sauberen
Differenzen bei 32k und den Q4_K_M-Messungen weiter unten, wo q8_0 gegenüber
f16 4 684 MiB spart. Das bleibt offen und ist bewusst nicht wegerklärt.

### autoFit ist keine Alternative, sondern eine Kürzung

`g-baseline` lief mit `autoFit: true` und lieferte 129,3 tok/s bei vollem
angeforderten Kontext. Das ist kein Widerspruch zu den 25 tok/s daneben:
**autoFit kürzt den Kontext still, bis er unter die Klippe passt.** Wer volle
202 752 Token braucht, muss `autoFit` abschalten — und fällt damit auf Q6_K
zwangsläufig über die Kante.

---

## 5. Flash Attention — der eine Schalter, der wirklich zählt

Nach der Klippe der größte Effekt, im Auslieferungszustand bereits richtig
gesetzt. Bei 32 768 Token und f16-Cache:

| | Generierung | bei 8 000 Token | Prefill |
|---|---:|---:|---:|
| Flash Attention an | **131,3** | **114,1** | 3 437 |
| Flash Attention aus | 113,3 | 47,3 | 2 503 |
| | −12,3 % | **−58,5 %** | −27 % |

Das Auseinanderlaufen ist der interessante Teil: Bei kurzem Kontext kostet das
Abschalten 12 %, bei 8 000 Token bereits 58 %. Ohne Flash Attention wächst der
Attention-Aufwand quadratisch mit der Kontextlänge. Bei einem Modell mit
202 752 Token Kontext ist das der Unterschied zwischen brauchbar und unbrauchbar.

Nebenbefund: **Ein quantisierter V-Cache erzwingt Flash Attention.**

```
Error: V Cache Quantization requires flash attention to be enabled.
```

Deshalb ließ sich der Schalter erst prüfen, nachdem der Cache auf f16 stand.

---

## 6. KV-Cache: f16 schlägt quantisiert — die Umkehrung der Vorrunde

Bei 32 768 Token, also diesseits der Klippe:

| KV-Cache | tok/s | bei 8k | VRAM |
|---|---:|---:|---:|
| **f16** | **131,3** | **114,6** | 26 141 |
| q4_0 | 127,4 | 107,1 | 24 968 |
| q8_0 | 126,8 | 107,2 | 25 392 |

2–3 %, knapp aber konsistent über dem Rauschboden von 1,1 %: Alle f16-Läufe
liegen über allen quantisierten. Bei 8 000 Token wächst der Abstand auf 7 %.

Entscheidend ist, dass **q4_0 und q8_0 gleich schnell sind**. Nicht die Größe
des Caches kostet, sondern dass er quantisiert ist — das Dequantisieren bei
jedem Attention-Schritt. Die Bit-Tiefe ändert daran nichts.

In der Flash-Next-Runde war `q8_0` kostenlos (17,60 gegen 17,50). Das ist kein
Widerspruch, sondern derselbe Mechanismus unter umgekehrten Vorzeichen: Dort war
VRAM knapp, der gesparte Platz kaufte einen zusätzlichen Expertenblock auf der
GPU, und dieser Gewinn überwog den Aufschlag bei weitem. Hier kauft der
gesparte Platz nichts, und der Aufschlag bleibt übrig.

**Übertragbar:** Ob ein quantisierter KV-Cache sich lohnt, hängt nicht am Cache,
sondern daran, ob das freigewordene VRAM in etwas umgesetzt werden kann.

---

## 7. Die Lösung: Q4_K_M

Q6_K scheitert am vollen Kontext, weil 23 474 MiB Gewichte plus 10 973 MiB
f16-Cache nicht in 32 623 MiB passen. Q4_K_M wiegt 17 292 MiB — es spart
**6,2 GB**, also genau die fehlende Größenordnung.

| Q4_K_M | Kontext | tok/s | bei 8k | VRAM | Reserve |
|---|---:|---:|---:|---:|---:|
| f16-Cache | **202 752** | **134,5** | 120,1 | 28 847 | 2,6 GB |
| q8_0-Cache | 202 752 | 131,5 | 112,2 | 24 163 | 7,3 GB |
| f16-Cache | 131 072 | 137,3 | 123,2 | 25 071 | 6,3 GB |
| f16-Cache | 32 768 | 137,6 | 123,3 | 19 961 | 11,5 GB |

Drei Dinge bestätigen sich hier unabhängig:

1. **f16 schlägt wieder q8_0** (+2,3 %), diesmal bei vollem Kontext — die Regel
   aus Abschnitt 6 gilt, sobald der Platz reicht.
2. **Der Kontext kostet jetzt tatsächlich etwas**: 137,6 bei 32k gegen 134,5 bei
   202k, also 2,3 %. Auf Q6_K war diese Achse flach, weil dort die Klippe alles
   überdeckte.
3. `loaded_ctx` meldet in allen Läufen 202 752 — der Kontext wird geladen, nicht
   still gekürzt.

**Q4_K_M mit vollem Kontext ist schneller als jede einzelne Q6_K-Konfiguration**,
auch schneller als deren Bestwert bei nur 32k Kontext (131,3).

---

## 8. Empfohlene Konfiguration — gesetzt

Datei `…\user-concrete-model-default-config\tuning\GLM-4.7-Flash-Q4KM-GGUF\GLM-4.7-Flash-Q4_K_M.gguf.json`

| Schlüssel | Wert | Begründung |
|---|---|---|
| `llm.load.contextLength` | `202752` | voller Kontext, kostet 2,3 % |
| `llm.load.llama.autoFit` | `false` | sonst kürzt LM Studio den Kontext still |
| `llm.load.llama.acceleration.offloadRatio` | `1` | alles auf die GPU |
| `llm.load.llama.flashAttention` | `true` | ohne ihn −58 % bei langem Kontext |
| `llm.load.llama.kCacheQuantizationType` | *unchecked* (f16) | +2,3 % gegenüber q8_0 |
| `llm.load.llama.vCacheQuantizationType` | *unchecked* (f16) | dito |
| `llm.load.numParallelSessions` | `1` | |

Verifikation unter dem Produktivnamen, zwei getrennte Ladevorgänge mit 10 bzw.
8 gewerteten Läufen: **137,59 und 133,94 tok/s**, VRAM 28 908 bzw. 28 980 MiB,
`loaded_ctx` beide Male 202 752. Bei 8 000 Token Kontext 119–123 tok/s, Prefill
~3 750 tok/s, TTFT 0,022–0,025 s.

Die 2,7 % zwischen den beiden Verifikationen liegen über dem an Q6_K
gemessenen Rauschboden von 1,1 %. Belastbar ist deshalb die Angabe
**134–138 tok/s**, nicht ein einzelner Wert daraus.

Q6_K ist auf Wunsch aus dem Index genommen. Beide Q6-Dateien liegen unberührt
weiter: die lmstudio-community-Fassung unter
`C:\llmmodelle-nvme\lmstudio-community\GLM-4.7-Flash-GGUF\`, die unsloth-Fassung
unter `D:\_ungenutzt\GLM-4.7-Flash-GGUF-unsloth\` (zusammen 47,6 GB).

---

## 9. Was nichts bringt

Rauschboden: **1,1 %** — drei Wiederholungen derselben Konfiguration über
getrennte Ladevorgänge ergaben 129,96 / 130,50 / 131,34 tok/s.

| Parameter | Messwert | Befund |
|---|---:|---|
| `evalBatchSize` 1024 | 129,3 | im Rauschen |
| `physicalBatchSize` 1024 | 129,9 | im Rauschen (Prefill aber +21 %) |
| `cpuThreadPoolSize` 8 | 129,9 | im Rauschen |
| `useUnifiedKvCache` aus | 130,2 | im Rauschen |
| `tryMmap` aus | 129,7 | im Rauschen |
| `keepModelInMemory` an | 130,8 | im Rauschen |
| Kontext 8k … 131k (Q6_K) | 126,5 … 129,2 | im Rauschen, solange unter der Klippe |

Die Threadzahl **muss** wirkungslos sein, und das ist keine Enttäuschung,
sondern die Bestätigung, dass die Aufteilung stimmt: Es liegt keine Schicht auf
der CPU, also gibt es für CPU-Threads nichts zu tun. Wäre hier ein Effekt
messbar, läge etwas im Argen.

Einzige Wirkung außerhalb der Generierung: `physicalBatchSize = 1024` hebt den
**Prefill** von 3 428 auf 4 141 tok/s (+21 %), ohne die Generierung zu berühren.

Ungemessen und bewusst nicht empfohlen bleibt `llm.load.numExperts` (Standard 4
von 64) — der einzige Parameter, der die Ausgabe selbst ändert statt nur, wo
gerechnet wird.

---

## 10. Methodisches

Ein Aufwärmlauf, sechs gewertete Läufe à 512 Token, Median. Die 512 sind
bewusst höher als die 128 der Flash-Next-Runde: Bei 130 tok/s wäre ein
128-Token-Lauf nach einer Sekunde vorbei, und die Anlaufkosten des ersten
Tokens würden dominieren.

**Die Zweigipfligkeit der Vorrunde tritt hier nicht auf.** In allen 54
gewerteten Läufen der Runden 1–2 lag die GPU im schnellen Taktzustand
([report_glm.py](report_glm.py) weist 0 von 54 aus). Das bestätigt die Vorhersage
aus TUNING-FLASH-NEXT.md, Abschnitt 3: Sobald die GPU durchgehend beschäftigt
ist, bleibt sie von selbst im Boost. Der fehlende Administrator-Zugriff für
`nvidia-smi -lgc` ist deshalb folgenlos.

### Drei Fehler dieser Runde, und was sie kosteten

**Erstens: ein Messwert wurde wegerklärt statt nachgemessen.** Die allererste
Messung ergab 24,6 tok/s, unmittelbar nachdem die 22,9-GiB-Datei geschrieben
worden war. Der naheliegende Verdacht lautete „Kaltstart, die Gewichte werden
noch von der Platte nachgeladen", und der Wert wurde als Artefakt verworfen. Er
war korrekt — das Modell lief mit vollem Kontext über der Klippe. Vier spätere
Läufe haben denselben Zustand reproduziert. Der wichtigste Befund der Runde lag
nach zehn Minuten vor und wurde zwei Stunden lang zugedeckt.

> Ein unerwarteter Messwert braucht eine **Wiederholung**, keine Erklärung. Eine
> plausible Geschichte ist besonders dann gefährlich, wenn sie den Wert
> wegerklärt, statt ihn zu untersuchen.

**Zweitens: eine laufende Messung wurde gestört.** Ein Ladetest während eines
aktiven Sweeps legte ein zweites 23-GiB-Modell auf dieselbe Karte. Alle
Messungen in diesem Fenster wurden verworfen und die Runde wiederholt.

**Drittens: der Modellschlüssel wurde mehrdeutig.** Nach dem Import der
Q4-Variante als `glm-4.7-flash-q4km` löste `lms load glm-4.7-flash` per
Präfix-Treffer auf die **Q4**-Datei auf — obwohl Q6 gemeint war. Zwei
vermeintliche Q6-Messungen waren in Wahrheit Q4-Messungen und wurden verworfen.
Das ist exakt die Falle aus TUNING-FLASH-NEXT.md, Abschnitt 8 („3 models match
the provided model key"), und sie wurde trotz Kenntnis erneut ausgelöst.

Konsequenz für den Sweep: `loaded_ctx` wird seitdem bei jedem Lauf aus
`/api/v0/models` mitprotokolliert. Ein Lauf, dessen geladener Kontext nicht zur
angeforderten Konfiguration passt, ist damit sofort erkennbar — genau daran ist
der Fehler aufgefallen. Sinnvoll wäre zusätzlich, die **Quantisierung** des
geladenen Modells mitzuschreiben; dann wäre er sofort statt erst über den
VRAM-Vergleich aufgefallen.

Sweep: [sweep_glm.py](sweep_glm.py) · Auswertung [report_glm.py](report_glm.py) ·
GGUF-Header [check_gguf.py](check_gguf.py) · Rohdaten
[results-glm.jsonl](results-glm.jsonl) (Q6_K) und
[results-glm-q4.jsonl](results-glm-q4.jsonl) (Q4_K_M).
