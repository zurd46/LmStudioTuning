# -*- coding: utf-8 -*-
"""Auswertung des GLM-4.7-Flash-Sweeps.

Uebernimmt die Modus-Trennung aus report_flash_next.py: Solange die GPU
zwischen zwei Taktzustaenden springt, misst der Median nicht den Parameter,
sondern wie viele Laeufe zufaellig im schnellen Zustand lagen. Genau daran ist
in der Flash-Next-Runde die Aussage "threads=4 ist optimal" gescheitert.

Erwartung fuer diese Runde: Da das Modell vollstaendig im VRAM liegt, ist die
GPU durchgehend beschaeftigt und sollte im Boost bleiben - die Spalte
"langsam" sollte also durchgehend 0 zeigen. Tut sie das nicht, ist der
Vergleich zwischen Konfigurationen ohne die Trennung nicht zulaessig.

Zusaetzlich zur Flash-Next-Fassung wird das VRAM gegen die Klippe gestellt:
in jener Runde brach der Durchsatz oberhalb von rund 32,1 von 32,6 GB
reproduzierbar um den Faktor 5-15 ein. Ob dieselbe Grenze hier gilt, ist die
zentrale Frage - deshalb steht sie in der Tabelle.
"""
import io, json, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results-glm.jsonl")

# Aus TUNING-FLASH-NEXT.md, Abschnitt 4 - dort fuenfmal unabhaengig getroffen.
KLIPPE_MIB = 32100


def split_modes(vals):
    """Trennt schnellen und langsamen Zustand an der groessten Luecke.

    Nur wenn die groesste Luecke deutlich ueber der uebrigen Streuung liegt,
    ist es ein Zustandswechsel und kein Rauschen - sonst gilt alles als ein
    Modus. Die absolute Untergrenze skaliert hier mit dem Niveau: bei 25 tok/s
    ist eine Luecke von 0,4 tok/s Rauschen, bei 8 tok/s war sie es nicht.
    """
    s = sorted(vals)
    if len(s) < 3:
        return [], s
    gaps = [(s[i + 1] - s[i], i) for i in range(len(s) - 1)]
    gmax, gi = max(gaps)
    span = s[-1] - s[0]
    if span > 0 and gmax > 0.4 * span and gmax > 0.04 * statistics.median(s):
        return s[:gi + 1], s[gi + 1:]
    return [], s


def main():
    if not os.path.exists(PATH):
        sys.exit("Keine Ergebnisse unter %s" % PATH)
    rows = [json.loads(l) for l in io.open(PATH, encoding="utf-8") if l.strip()]

    entries = []
    for r in rows:
        vals = r.get("gen_tok_s_all") or []
        if not vals:
            entries.append((r, None, None, None))
            continue
        slow, fast = split_modes(vals)
        entries.append((r, statistics.median(fast), len(slow), len(vals)))

    ranked = sorted([e for e in entries if e[1]], key=lambda e: -e[1])
    best = ranked[0][1] if ranked else None
    base = next((e[1] for e in entries if e[0]["config"] == "g-baseline"), None)

    print("%-22s %8s %8s %8s %8s %7s %8s %8s  %s" % (
        "Konfiguration", "schnell", "gesamt", "langsam", "VRAM", "Rest",
        "8k-ctx", "Prefill", "Delta"))
    print("-" * 108)
    for r, fast, n_slow, n in ranked:
        vram = r.get("vram_mib") or 0
        rest = KLIPPE_MIB - vram if vram else 0
        delta = ("%+.1f%%" % ((fast / base - 1) * 100)) if base else "-"
        print("%-22s %8.2f %8.2f %4d/%-3d %8d %7d %8s %8s  %s" % (
            r["config"], fast, r.get("gen_tok_s_median", 0), n_slow, n,
            vram, rest,
            ("%.1f" % r["deep_gen_tok_s"]) if r.get("deep_gen_tok_s") else "-",
            ("%.0f" % r["prefill_tok_s"]) if r.get("prefill_tok_s") else "-",
            delta))

    fails = [r for r, f, s, n in entries if f is None]
    if fails:
        print("\n--- ohne Messwerte ---")
        for r in fails:
            msg = (r.get("error") or "keine Messwerte").replace("\n", " ")
            print("%-22s %s" % (r["config"], msg[:80]))

    if base and best:
        print("\nBaseline (autoFit, Auslieferungszustand): %.2f tok/s" % base)
        print("Bester Wert:                              %.2f tok/s  (%+.1f %%)"
              % (best, (best / base - 1) * 100))

    total_slow = sum(s for r, f, s, n in entries if f)
    total_runs = sum(n for r, f, s, n in entries if f)
    if total_runs:
        print("\nLaeufe im langsamen Taktzustand: %d von %d (%.0f %%)."
              % (total_slow, total_runs, 100.0 * total_slow / total_runs))
        if total_slow:
            print("Vergleiche gehoeren dann ueber die Spalte 'schnell' gezogen.")

    # Die Klippe ist die bestimmende Randbedingung der Vorrunde. Ob sie hier
    # ueberhaupt erreicht wird, entscheidet ueber die ganze Strategie.
    ueber = [(r["config"], r.get("vram_mib"), f)
             for r, f, s, n in entries if f and (r.get("vram_mib") or 0) > KLIPPE_MIB]
    if ueber:
        print("\nOberhalb der VRAM-Klippe (%d MiB):" % KLIPPE_MIB)
        for c, v, f in ueber:
            print("  %-22s %6d MiB  %6.2f tok/s" % (c, v, f))


if __name__ == "__main__":
    main()
