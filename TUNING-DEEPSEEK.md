# DeepSeek-V4-Flash-0731 — Tuning-Protokoll

Hardware: RTX PRO 4500 Blackwell (32 GB) · Ryzen 9 5950X (16C/32T) · 128 GB DDR4 ·
NVMe 990 PRO (C:) + SATA 870 EVO (D:) · LM Studio, llama.cpp-CUDA12 2.31.2

**Endstand: 3,05 tok/s** mit der Standardkonfiguration. Keine der 20 getesteten
Konfigurationen war schneller.

---

## 1. Warum nicht die MXFP4-Variante

Ursprünglich lag `lmstudio-community/DeepSeek-V4-Flash-0731-GGUF` (MXFP4, **156,4 GB**)
lokal. Das übersteigt RAM + VRAM (128 + 32 = 160 GB brutto, ~140 GB nutzbar). Beim
ersten Inferenz-Request ist die Engine beim Einpagen abgestürzt:

```
[07:45:48][ERROR][deepseek/deepseek-v4-flash] Error: Channel Error
```

LM Studio hat die Dateien danach selbst entfernt (D: von 366 GB auf 220 GB belegt).
Ersetzt durch `unsloth/DeepSeek-V4-Flash-0731-GGUF` **UD-Q2_K_XL, 96,83 GB (90,18 GiB)**
— vollständig resident, lädt in 53 s von der NVMe.

Nebenbefund: Die Modelle lagen auf der SATA-SSD (~210 MB/s gemessen), nicht auf der
NVMe. Verlagert per Junction `D:\llmmodelle\unsloth\...` → `C:\llmmodelle-nvme\...`,
damit LM Studio weiter über D: indiziert, die Bytes aber auf der 990 PRO liegen.

---

## 2. Messergebnisse

Prompt identisch, Temperatur 0, bester von zwei Läufen nach verworfenem Warmup.

| Konfiguration | tok/s | Prefill tok/s | VRAM |
|---|---|---|---|
| **Standard (Baseline)** | **3,05** | 73,1 | 2 245 MiB |
| Wiederholung | 3,05 | 73,6 | 2 116 MiB |
| `offloadRatio 0.25` + `autoFit=false` | 3,05 | 72,8 | 2 237 MiB |
| `--gpu max` | **0,61** | 81,1 | 32 097 MiB |
| Threads 8 | 2,96 | 74,0 | 2 095 MiB |
| Threads 16 | 2,94 | 73,4 | 2 095 MiB |
| Threads 24 | 2,85 | 74,1 | 2 095 MiB |
| Threads 32 | 2,71 | 73,4 | 2 095 MiB |
| Eval-Batch 512 | 3,04 | 73,2 | 2 095 MiB |
| Eval-Batch 2048 | 3,04 | 74,3 | 2 095 MiB |
| KV-Cache f16 statt q8_0 | 2,96 | 73,5 | 2 093 MiB |
| Flash-Attention an | 3,04 | 73,0 | 2 095 MiB |
| `parallel=1` | 3,04 | 72,5 | 2 095 MiB |
| Kontext 32k statt 4k | 3,04 | 73,9 | 2 129 MiB |

Streuung zwischen identischen Läufen: < 0,01 tok/s. Die Unterschiede oben sind
also real, aber sämtlich klein — bis auf `--gpu max`.

---

## 3. Die drei Befunde, die zählen

### GPU-Offload ist kontraproduktiv, nicht unmöglich

Bruchteil-Ratios (`--gpu 0.25`, `--gpu 0.5`, `offloadRatio` in der Config, mit und
ohne `autoFit=false`) bleiben **wirkungslos** — VRAM verharrt bei ~2,2 GB.
`--gpu max` greift dagegen und füllt 32 097 MiB — und ist mit 0,61 tok/s **fünfmal
langsamer** als reine CPU-Ausführung.

Kontrollmessung im selben Lauf: `qwen3.8-27b-q4km` belegt 29 348 MiB. Die GPU ist
also intakt; der Effekt gehört zum Modell. Ursache: Von 90 GiB Gewichten passen
~30 GiB ins VRAM. Bei 256 Experten mit 6 aktiven pro Token liegen die benötigten
Experten in jeder Schicht teils auf der GPU, teils im RAM — jedes Token erzeugt
PCIe-Transfers in beide Richtungen. Der Bus wird zum Flaschenhals.

**Konsequenz: die 32 GB VRAM sind für dieses Modell nicht nutzbar.**

### `numExperts` ist nicht änderbar

Der direkteste Bandbreiten-Hebel — weniger aktive Experten pro Token — scheitert
am Modellformat:

```
error loading model: check_tensor_dims: tensor 'blk.0.ffn_gate_tid2eid.weight'
has wrong shape; expected 4, 129280, got 6, 129280
```

Die Expertenzahl steckt als Tensor-Dimension im GGUF (`ffn_gate_tid2eid`, eine
Token-ID→Experten-ID-Abbildung) und ist zur Ladezeit nicht überschreibbar.

### DSpark ist in der Engine vorhanden, aber über LM Studio nicht erreichbar

`llama.dll` enthält die vollständige Implementierung:

```
DSpark DSV4 draft expects sqrtsoftplus MoE scoring
DSpark decoder requires the target model's token embeddings
DSpark decoder requires the target model's output projection
--spec-type / LLAMA_ARG_SPEC_TYPE
```

Die beiden mittleren Zeilen erklären, warum es über LM Studio scheitert: Der Drafter
bringt bewusst **keine** eigenen Embeddings und keinen Output-Head mit, sondern leiht
sich beide vom Zielmodell. LM Studios Modell-Registry nimmt ihn deshalb nicht auf.
Er wird zwar indiziert (`deepseek-v4-flash-0731-dspark` steht im Index-Cache), taucht
aber nicht in `lms ls` auf, und der Loader meldet:

```
Draft model "deepseek-v4-flash-0731-dspark" could not be resolved:
Cannot find model "deepseek-v4-flash-0731-dspark".
```

Getestet mit dem Drafter im gemeinsamen Repo-Ordner, in einem eigenen Repo-Ordner,
über vier verschiedene Bezeichner-Schreibweisen und nach vollständigem Neustart von
LM Studio. Alle scheitern gleich.

LM Studio bietet nur zwei Modi an:
- `--speculative-draft-simple` — verlangt ein vollwertiges eigenständiges Modell
- `--speculative-draft-mtp` — verlangt einen MTP-Head; bestätigt nicht vorhanden:
  `MTP speculative decoding requires a GGUF model with a bundled supported MTP head`
  (deckt sich mit der unsloth-Doku: das 0731-Checkpoint hat einen DSpark-Drafter,
  keinen MTP-Head)

Der dokumentierte Weg `--spec-type draft-dspark` ist in der Oberfläche nicht
vorgesehen. Die mitgelieferte `llama-server.exe` ist nicht als CLI ansprechbar
(`--help` → Exit 254, keine Ausgabe); LM Studio steuert sie über ein eigenes
Protokoll.

---

## 4. Wo die Grenze wirklich liegt

Pro Token gelesene Gewichtsmenge: bei 7 von 257 Experten (6 geroutet + 1 shared)
etwa 90 GiB × 7/257 ≈ **2,5 GiB**, plus Attention und Shared-Anteile — grob 3 GiB.

Bei 3,05 tok/s entspricht das rund **9 GB/s effektivem Durchsatz**. Dual-Channel
DDR4-3200 liefert theoretisch 51,2 GB/s. Es werden also nur etwa **18 %** der
Speicherbandbreite ausgeschöpft.

Der Engpass ist damit **nicht** die rohe Bandbreite, sondern der wahllose Zugriff
über 256 Experten: viele kleine, verstreute Lesezugriffe statt weniger großer.
Genau dagegen hilft mehr Rechenarbeit pro Gewichtsdurchlauf — also spekulatives
Decoding. Das erklärt, warum DSpark der einzige Hebel mit echtem Potenzial ist und
warum Threads, Batch-Größe und KV-Quantisierung nichts bewirken.

---

## 5. Empfohlene Konfiguration

Die Standardeinstellungen. Konkret:

| Einstellung | Wert | Begründung |
|---|---|---|
| GPU-Offload | aus / Standard | `--gpu max` kostet Faktor 5 |
| KV-Cache | q8_0 | minimal besser als f16 (3,05 vs 2,96) |
| CPU-Threads | Standard | jede explizite Vorgabe war langsamer |
| Eval-Batch | Standard | ohne messbaren Effekt |
| Kontext | frei wählbar | 4k und 32k messen gleich |

Kontextlänge kostet hier nichts — bis 32k gemessen, ohne Einbußen.

---

## 6. Was noch möglich wäre

**Eigener llama.cpp-Build (b10269+) mit `--spec-type draft-dspark`.** Der Drafter
(10,15 GB) liegt bereits unter
`C:\llmmodelle-nvme\unsloth\DeepSeek-V4-Flash-0731-DSpark-GGUF\`. Läuft außerhalb
von LM Studio. Erwartung: spürbarer Gewinn, weil der Engpass Zugriffslatenz ist und
nicht Bandbreite — belastbar beziffern lässt es sich erst nach der Messung.

**Kleinere Quantisierung.** UD-IQ1_S (~77 GiB) liest ~15 % weniger pro Token, was
etwa 3,5 tok/s entspräche. Wenig Gewinn für spürbaren Qualitätsverlust.

Was **nicht** hilft: mehr RAM (das Modell ist bereits vollständig resident), eine
schnellere Platte (nur Ladezeit), eine größere GPU unterhalb von ~96 GB VRAM
(Teil-Offload bleibt kontraproduktiv).
