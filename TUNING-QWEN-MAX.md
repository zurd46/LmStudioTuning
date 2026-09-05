# Qwen3.8 27B Q4_K_M — Maximal-Tuning (Runde 2)

Gemessen am 2026-09-01. Ziel: maximale tok/s ohne Nebenbedingungen — anders als in
Runde 1 ([TUNING.md](TUNING.md)), wo Kontext auf 262 144 und KV-Cache auf `q8_0`
festgelegt waren.

**Ergebnis in einem Satz:** Die zwei wirksamen Hebel sind ein SM-Taktboden im
Treiber (**+26 %**) und LM Studios standardmäßig aktives spekulatives Decoding
(**+12 %**) — beide muss man nicht einstellen, sondern nur in Ruhe lassen bzw.
einmal setzen. Jeder explizit gesetzte Ladeparameter macht es gleich gut oder
schlechter; die in Runde 1 empfohlene MTP-Konfiguration ist **3,5 % langsamer** als
gar nichts zu setzen.

| | tok/s (Median) |
|---|---:|
| vor dem Tuning (Runde-1-Konfiguration, ohne Taktboden) | ~31,7 |
| **empfohlen (Standardwerte + SM-Taktboden)** | **40,4** |
| dieselbe Konfiguration mit abgeschaltetem Draft-Decoding | 35,9 |

---

## 1. Der eigentliche Fund: die Karte pendelte zwischen zwei Zuständen

Der Sweep war zunächst wertlos, weil zehn identische Läufe derselben Konfiguration
zwischen 28,65 und 39,68 tok/s streuten — **38 % Spanne** bei einem zu messenden
Effekt von wenigen Prozent. Die Verteilung war nicht verrauscht, sondern
**zweigipflig**: Werte lagen entweder bei ~29 oder bei ~38.

Der Zähler `SW Power Capping` stand bei 1 621 s — die GPU verbrachte etwa die Hälfte
der Inferenzzeit in der Drosselung. Ursache ist der SM-Takt, der zwischen zwei
Performance-States sprang (1287 gegen ~1525 MHz).

Drei Zustände im Vergleich, je 10 Läufe derselben Konfiguration:

| Treibereinstellung | Median | Spanne | SM-Takt | Speichertakt | Leistung |
|---|---:|---:|---:|---:|---:|
| keine | 31,7 | 38 % | ~1525 | 7001 ↔ 14001 | bis 200 W |
| `-lmc 14001` | 29,2 | 0,7 % | 1287 | 13 365 fest | 92 W |
| **`-lgc 1600,3090`** | **39,8** | 5,0 % | **2456** | 13 314 | 185 W |

Bemerkenswert: Den Speichertakt festzunageln stabilisiert zwar perfekt, nagelt die
Karte aber im *langsamen* State fest — 29,2 tok/s bei nur 92 W von 200 W. Der
Speichertakt-Mittelwert war ohnehin in allen Zuständen ähnlich (~13 300); die
Einbrüche auf 7001 MHz waren also nicht die Ursache. Entscheidend ist der SM-Takt.

**Anwenden** (Administrator-Konsole, überlebt keinen Neustart):

```
nvidia-smi -lgc 1600,3090
```

Zurücksetzen mit `nvidia-smi -rgc`. Für Dauerbetrieb beim Systemstart setzen.
Der Wert 1600 ist ein Treffer, nicht nachweislich das Optimum — 2000 und 2400 sind
ungetestet, der Spielraum ist bei 185 W von 200 W aber begrenzt.

---

## 2. Sweep-Ergebnisse

24 Konfigurationen, je ein Aufwärmlauf und **10 gewertete Läufe**, Median gewertet.
Δ bezogen auf `q-baseline-262k-q8`. Alle Läufe mit gesetztem SM-Taktboden.

| Konfiguration | Median | Δ | Spanne | @8.5k | Prefill | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `q-ctx4k` | 40,84 | +2,2 % | 0,7 % | – | – | 18 190 |
| `q-kv-f16-32k` | 40,72 | +1,9 % | 1,8 % | 40,71 | 1325 | 20 246 |
| `q-ctx131k` | 40,69 | +1,8 % | 1,5 % | 40,44 | 1303 | 23 566 |
| `q-threads16` | 40,47 | +1,3 % | 0,9 % | 40,15 | 1307 | 29 198 |
| `q-directio` | 40,44 | +1,2 % | 1,6 % | 39,75 | 1310 | 29 198 |
| **`q-baseline-wdh`** | **40,42** | **+1,1 %** | 1,0 % | 40,02 | 1303 | 29 198 |
| `q-physbatch-512` | 40,41 | +1,1 % | 0,9 % | 40,15 | 1303 | 29 198 |
| `q-kv-q4-262k` | 40,38 | +1,0 % | 1,6 % | **42,22** | 1314 | 25 102 |
| `q-autofit-off` | 40,38 | +1,0 % | 0,7 % | 39,38 | 1304 | 29 198 |
| `q-threads8` | 40,37 | +1,0 % | 1,5 % | 40,11 | 1306 | 29 198 |
| `q-kvgpu-on` | 40,32 | +0,9 % | 1,9 % | 39,77 | 1305 | 29 198 |
| `q-ctx16k` | 40,31 | +0,9 % | 0,8 % | 40,13 | 1312 | 18 668 |
| `q-mtp-max3-min2` | 40,25 | +0,7 % | 1,2 % | 40,07 | 1306 | 29 453 |
| `q-physbatch-2048` | 40,25 | +0,7 % | 1,5 % | 39,44 | 1289 | 31 178 |
| `q-mtp-max2-min1` | 40,22 | +0,6 % | 1,4 % | 39,94 | 1306 | 29 453 |
| `q-mtp-max6` | 40,14 | +0,4 % | 1,0 % | 39,94 | 1307 | 29 453 |
| `q-mtp-max2` | 40,13 | +0,4 % | 0,8 % | 39,87 | 1306 | 29 453 |
| `q-mtp-max1` | 40,11 | +0,4 % | 1,4 % | 39,82 | 1307 | 29 453 |
| `q-mtp-max4` | 40,10 | +0,3 % | 1,4 % | 39,93 | 1309 | 29 453 |
| `q-mtp-max3` | 40,05 | +0,2 % | 2,0 % | 39,87 | 1307 | 29 453 |
| `q-baseline-262k-q8` | 39,97 | Standard | 1,1 % | 38,90 | 1299 | 29 453 |
| `q-mtp-max2-plus-draft2` | 38,94 | **−2,6 %** | 3,2 % | 38,81 | 1308 | 29 303 |
| `q-r1-best-draft2` | 38,91 | **−2,7 %** | 3,9 % | 38,86 | 1313 | 29 303 |
| `q-kv-f16-262k` | – | lädt nicht | – | – | – | – |

**Die entscheidende Zeile ist `q-baseline-wdh`:** dieselbe Konfiguration wie die
Baseline, gemessen an anderer Stelle des Sweeps — und 1,1 % schneller. Das ist der
Rauschboden zwischen zwei Ladevorgängen. Alles im Bereich 39,97 bis 40,47 ist damit
ununterscheidbar.

`q-kv-f16-262k` bricht ab: f16-KV bei 262k sprengt den VRAM (32 160 von 32 623 MiB),
der Cache wird über PCIe ausgelagert und die Generierung läuft in den Timeout.

---

## 3. Zwei Korrekturen an Runde 1

### Die MTP-Parameter sind wirkungslos — spekulatives Decoding selbst aber nicht

Alle acht MTP-Varianten liegen zwischen +0,2 % und +0,7 % gegenüber der Baseline,
also unterhalb des Rauschbodens von 1,1 %. Die dedizierten Keys `draftMtpMaxTokens`
und `draftMtpMinTokens`, die in Runde 1 gar nicht gesetzt wurden, ändern nichts.

**Der Grund ist aber ein anderer als zunächst angenommen:** Werden die
`speculativeDecoding`-Keys weggelassen, ist Draft-Decoding nicht aus, sondern
LM Studios Default greift — und der hat es für dieses Modell an. Sichtbar wird das
im `usage`-Block jeder Antwort:

```
total_draft_tokens_count: 926
accepted_draft_tokens_count: 490
```

Alle „Baseline"-Läufe dieses Sweeps liefen also bereits mit spekulativem Decoding,
weshalb die MTP-Varianten nichts hinzufügen konnten. Explizit abgeschaltet
(`draftMtp: false` **und** `draftSimple: false`), blockweise gegen den Default
gemessen, 15 Läufe je Seite:

```
Default (an) : Median 40,35   (40,12 – 40,73)
explizit aus : Median 35,94   (35,60 – 36,17)     −10,9 %
```

Die Verteilungen überlappen nicht. **Spekulatives Decoding trägt +12,3 % bei** und
ist der zweitstärkste Hebel nach dem Taktboden — er lässt sich nur nicht durch
Parameter verbessern, weil der Default bereits optimal ist.

Die Trefferquote hängt stark vom Inhalt ab: 53 % bei freiem Fließtext, 82 % beim
Aufzählen — entsprechend schwankt der reale Durchsatz zwischen ~40 und ~55 tok/s.

Runde 1 meldete **+4,7 %** dafür, `draftMaxTokens=2` zusätzlich zu setzen. Diese Zahl
entstand aus 4 % Streuung und der Auswertung von **Bestwerten statt Medianen**. Bei
zehn Messungen je Konfiguration misst dieselbe Einstellung −3,5 % gegenüber dem
Default.

### Die empfohlene Konfiguration war die langsamste

`draftMaxTokens` zusammen mit `draftMtp` zu setzen kostet **2,7 %** gegenüber der
Sweep-Baseline, **3,5 %** gegenüber dem im A/B-Test gemessenen Default (40,35). Der
Effekt ist reproduzierbar: beide Konfigurationen, die es verwenden, landen bei 38,9 —
als einzige unterhalb von 39,9, mit deutlichem Abstand zum Feld.

Die Taktdaten erklären es: Diese beiden Läufe haben den **höchsten** SM-Takt
(2504 und 2561 gegen ~2390 im Feld) bei der **niedrigsten** Leistungsaufnahme.
Es wird Draft-Rechenarbeit geleistet, die verworfen wird.

Das war die in Runde 1 empfohlene und seither aktive Produktivkonfiguration.

---

## 4. Kontextlänge — verschränkt gegengeprüft

Der kurze Kontext war der einzige Kandidat oberhalb des Rauschens. Blockweise
abwechselnd gemessen, 15 Läufe je Seite:

```
262k : Median 40,27   (39,91 – 40,67)
4k   : Median 40,81   (40,15 – 41,20)          +1,3 %
```

In allen drei Blöcken lag 4k vorn — der Effekt ist real, aber 1,3 % rechtfertigen
nicht den Verzicht auf den 64-fachen Kontext. Bei 8 506 Token Prompt fällt die Rate
kaum ab (40,0 gegen 40,3), der Prefill bleibt bei ~1300 tok/s. **Kontext ist bei
diesem Modell praktisch gratis.**

Nebenbefund: `q-kv-q4-262k` liefert im Langkontext-Lauf mit **42,22 tok/s** den
besten Wert des gesamten Sweeps — bei langen Prompts spart der kleinere KV-Cache
messbar Bandbreite. Für kurze Prompts bringt es nichts (40,38). Wer überwiegend mit
gefülltem Kontext arbeitet, sollte `q4_0` gegen `q8_0` gegentesten.

---

## 5. Empfohlene Konfiguration — gesetzt

Datei `…\user-concrete-model-default-config\tuning\Qwen3.8-27B-Q4KM-GGUF\Qwen3.8-27B-Q4_K_M.gguf.json`:

| Parameter | Wert |
|---|---|
| `contextLength` | 262 144 |
| `numParallelSessions` | 1 |
| `kCacheQuantizationType` | `q8_0` |
| `vCacheQuantizationType` | `q8_0` |
| alles Übrige | LM-Studio-Standard |

Die `speculativeDecoding`-Keys sind **bewusst nicht gesetzt** — damit greift
LM Studios Default, der Draft-Decoding aktiviert und die besten Werte liefert. Sie
zu setzen macht es schlechter, sie auf `false` zu setzen kostet 11 %.

Flash Attention nicht setzen — mit `q8_0`-KV ist es ohnehin Pflicht und wird
automatisch aktiviert (Runde 1: `kv-q8-flash-off` lädt nicht).

Verifikation nach dem Anwenden, 10 Läufe: **Median 40,53 tok/s, Spanne 1,6 %.**

Dazu treiberseitig `nvidia-smi -lgc 1600,3090`.

---

## 6. Methodische Lehre

Zwei Messfehler in dieser Runde, beide selbstverschuldet und beide teuer:

1. Die erste Sampler-Fassung rief `nvidia-smi` zweimal pro Sekunde als eigenen
   Prozess auf, **während** der gewerteten Läufe. Das drückte den Median von 38,2
   auf 30,0 — ein Messfehler von 20 %, größer als jeder gesuchte Effekt. Jetzt läuft
   genau ein streamender Prozess, und nur um einen separaten, nicht gewerteten Lauf.
2. Ohne Zeitlimit in `bench.run` blieb der Sweep 14 Minuten an einer Konfiguration
   hängen, die den VRAM sprengte. Jetzt bricht ein Lauf nach 120 s ab.

Und die inhaltliche Lehre: Bei Effekten von wenigen Prozent entscheidet die
Messumgebung mehr als der gemessene Parameter. Bevor überhaupt ein Sweep sinnvoll
ist, muss die Streuung zweier identischer Läufe kleiner sein als der gesuchte Effekt.
In Runde 1 war sie es nicht — und die Empfehlung, die daraus folgte, war falsch.
