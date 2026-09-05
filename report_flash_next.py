# -*- coding: utf-8 -*-
"""Auswertung des Flash-Next-Sweeps - mit Trennung der zwei Betriebszustaende.

Warum dieses Skript existiert: Bei diesem Modell steht die GPU mitten in der
Inferenz meist auf pstate P8 und springt unvorhersehbar in den schnellen Zustand.
Fast jede Konfiguration liefert deshalb eine ZWEIGIPFLIGE Verteilung - typisch
vier Laeufe bei ~8,0 und zwei bei ~5,0 tok/s.

Der Median ueber so einer Verteilung misst nicht den Parameter, sondern das
Glueck bei der Taktverteilung. Genau daran ist in Runde 5 die Aussage
"threads=4 ist optimal" gescheitert: threads=4 hatte zufaellig keinen einzigen
langsamen Lauf, threads=8 hatte zwei - der Medianabstand von 2 % war reines
Artefakt, die schnellen Zustaende beider lagen gleichauf.

Deshalb wird hier getrennt ausgewiesen:
  * Median gesamt      - was der Sweep protokolliert hat
  * Median schnell     - der Wert, der den Parameter beschreibt
  * Anteil langsam     - wie stark der Lauf vom Taktzustand betroffen war

Vergleiche zwischen Konfigurationen gehoeren ueber "Median schnell" gezogen, und
auch dort erst ab einem Abstand von rund 1,5 % (Rauschboden zweier identischer
Laeufe ueber getrennte Ladevorgaenge).

Sobald der GPU-Taktboden gesetzt ist (nvidia-smi -lgc 1600,3090), sollte die
Spalte "Anteil langsam" durchgehend 0 zeigen. Tut sie das nicht, greift der Lock
nicht.
"""
import io, json, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results-flash-next.jsonl")


def split_modes(vals):
    """Trennt schnellen und langsamen Zustand an der groessten Luecke.

    Nur wenn die groesste Luecke deutlich ueber der uebrigen Streuung liegt, ist
    es ein Zustandswechsel und kein Rauschen - sonst gilt alles als ein Modus.
    """
    s = sorted(vals)
    if len(s) < 3:
        return [], s
    gaps = [(s[i + 1] - s[i], i) for i in range(len(s) - 1)]
    gmax, gi = max(gaps)
    span = s[-1] - s[0]
    if span > 0 and gmax > 0.4 * span and gmax > 0.4:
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
    base = next((e[1] for e in entries if e[0]["config"] == "f-baseline"), None)

    print("%-30s %8s %8s %9s %8s %8s  %s" % (
        "Konfiguration", "schnell", "gesamt", "langsam", "VRAM", "Delta", "Aufteilung"))
    print("-" * 100)
    for r, fast, n_slow, n in ranked:
        vram = r.get("vram_mib") or 0
        p = r.get("params") or {}
        # Zwei verschiedene Regime, die sich nicht vergleichen lassen:
        #   blockweise  - ganze Bloecke auf die GPU, je 1,79 GiB. Daraus laesst
        #                 sich die Blockzahl zurueckrechnen.
        #   Experten-CPU - alle 48 Bloecke dicht auf der GPU, nur die Experten
        #                 anteilig auf der CPU. Die Blockrechnung gilt hier nicht.
        if p.get("n_cpu_moe") is not None:
            mode = "MoE-CPU r=%.2f" % p["n_cpu_moe"]
        elif vram:
            mode = "blockweise ~%.0f Bl." % (vram / 1024.0 / 1.79)
        else:
            mode = "-"
        delta = ("%+.1f%%" % ((fast / base - 1) * 100)) if base else "-"
        print("%-30s %8.2f %8.2f %5d/%-3d %8d %8s  %s" % (
            r["config"], fast, r.get("gen_tok_s_median", 0), n_slow, n,
            vram, delta, mode))

    fails = [r for r, f, s, n in entries if f is None]
    for r in fails:
        print("%-30s %s" % (r["config"], r.get("error", "keine Messwerte")[:50]))

    if base and best:
        print("\nBaseline (autoFit, Standard): %.2f tok/s" % base)
        print("Bester Wert:                  %.2f tok/s  (%+.1f %%)"
              % (best, (best / base - 1) * 100))

    total_slow = sum(s for r, f, s, n in entries if f)
    total_runs = sum(n for r, f, s, n in entries if f)
    if total_runs:
        print("\nLaeufe im langsamen Taktzustand: %d von %d (%.0f %%)."
              % (total_slow, total_runs, 100.0 * total_slow / total_runs))
        if total_slow:
            print("Der GPU-Taktboden ist nicht gesetzt - siehe TUNING-FLASH-NEXT.md,")
            print("Abschnitt 8. Solange er fehlt, sind Abstaende unter 1,5 % nicht")
            print("interpretierbar.")


if __name__ == "__main__":
    main()
