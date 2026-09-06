# -*- coding: utf-8 -*-
"""Liest Metadaten und Tensornamen eines GGUF - ohne Abhaengigkeiten.

Zweck in dieser Runde: feststellen, ob die Konvertierung den MTP-Head des
Basismodells (num_nextn_predict_layers = 1) uebernommen hat. In der
Flash-Next-Runde war genau das die Frage, die spekulatives Decoding
entschieden hat - dort fehlten die nextn-Tensoren, und alle Ladeversuche
mussten scheitern. Das laesst sich in Sekunden pruefen statt in Sweeps.

Gelesen wird nur der Header; die 22,9 GiB Gewichte werden nicht angefasst.
"""
import io, json, os, struct, sys

# GGUF-Werttypen laut Spezifikation (ggml/docs/gguf.md).
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
_FIXED = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
          F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d"}


class Reader(object):
    def __init__(self, fh):
        self.fh = fh

    def raw(self, n):
        b = self.fh.read(n)
        if len(b) != n:
            raise EOFError("Datei endet mitten im Header")
        return b

    def fixed(self, t):
        fmt = _FIXED[t]
        return struct.unpack(fmt, self.raw(struct.calcsize(fmt)))[0]

    def string(self):
        return self.raw(self.fixed(U64)).decode("utf-8", "replace")

    def value(self, t):
        if t == STRING:
            return self.string()
        if t == ARRAY:
            et = self.fixed(U32)
            n = self.fixed(U64)
            # Lange Arrays (Tokenizer-Vokabular, ~155k Eintraege) werden
            # gelesen, aber nur gezaehlt - sonst sprengt die Ausgabe alles.
            vals = [self.value(et) for _ in range(n)]
            return vals if n <= 16 else {"array": n, "erste": vals[:4]}
        return self.fixed(t)


def read_header(path):
    with io.open(path, "rb") as fh:
        r = Reader(fh)
        magic = r.raw(4)
        if magic != b"GGUF":
            raise SystemExit("Kein GGUF: Magic ist %r" % magic)
        version = r.fixed(U32)
        n_tensors = r.fixed(U64)
        n_kv = r.fixed(U64)

        meta = {}
        for _ in range(n_kv):
            k = r.string()
            meta[k] = r.value(r.fixed(U32))

        names = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.fixed(U64) for _ in range(r.fixed(U32))]
            ttype = r.fixed(U32)
            r.fixed(U64)  # offset
            names.append((name, dims, ttype))
    return version, meta, names


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else (
        r"C:\llmmodelle-nvme\lmstudio-community\GLM-4.7-Flash-GGUF"
        r"\GLM-4.7-Flash-Q6_K.gguf")
    if not os.path.exists(path):
        raise SystemExit("Nicht gefunden: %s" % path)

    version, meta, names = read_header(path)
    print("GGUF v%d, %d Tensoren, %d Metadaten-Schluessel\n"
          % (version, len(names), len(meta)))

    print("--- Architektur ---")
    for k in sorted(meta):
        if k.startswith("tokenizer."):
            continue
        v = meta[k]
        if isinstance(v, dict):
            v = "[%d Werte]" % v["array"]
        print("  %-52s %s" % (k, str(v)[:70]))

    # Die eigentliche Frage dieser Runde.
    print("\n--- MTP / spekulatives Decoding ---")
    mtp = [n for n, d, t in names
           if "nextn" in n or ".mtp" in n or n.startswith("mtp")]
    if mtp:
        print("  MTP-Head VORHANDEN - %d Tensoren:" % len(mtp))
        for n, d, t in names:
            if n in mtp:
                print("    %-46s %s" % (n, d))
    else:
        print("  KEIN MTP-Head im GGUF (keine nextn-/mtp-Tensoren).")
        print("  draftMtp kann damit nicht funktionieren - wie bei Flash-Next.")

    # Gewichtsverteilung: was wird pro Token wirklich gelesen? Bei einem
    # Modell, das vollstaendig ins VRAM passt, ist das keine Offload-Frage
    # mehr, sondern die Obergrenze der Bandbreitenrechnung.
    exps = sum(1 for n, d, t in names if "_exps" in n)
    print("\n--- Struktur ---")
    print("  Tensoren mit Expertengewichten (_exps): %d" % exps)
    blocks = set()
    for n, d, t in names:
        parts = n.split(".")
        if len(parts) > 2 and parts[0] == "blk":
            blocks.add(parts[1])
    print("  Bloecke: %d" % len(blocks))


if __name__ == "__main__":
    main()
