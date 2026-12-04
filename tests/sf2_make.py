"""Builds a tiny but valid SoundFont 2 file for tests (no real fonts needed)."""
import struct

import numpy as np


def _chunk(cid, data):
    return cid + struct.pack("<I", len(data)) + data + (b"\0" if len(data) & 1 else b"")


def _list(ltype, *chunks):
    return _chunk(b"LIST", ltype + b"".join(chunks))


def _n(name):
    return name.encode().ljust(20, b"\0")[:20]


def make_sf2(version=2):
    sr = 44100
    t = np.arange(sr) / sr
    sine = (np.sin(2 * np.pi * 261.6256 * t) * 20000).astype(np.int16)           # C4, 1 s, looped
    kick = (np.sin(2 * np.pi * (60 + 120 * np.exp(-t[:8000] * 40)) * t[:8000]) * np.exp(-t[:8000] * 12) * 30000).astype(np.int16)
    rng = np.random.default_rng(3)
    snare = (rng.uniform(-1, 1, 6000) * np.exp(-np.arange(6000) / 1200) * 26000).astype(np.int16)
    parts, shdr, pos = [], b"", 0
    for name, arr, loop, root in (("Sine", sine, True, 60), ("Kick", kick, False, 36), ("Snare", snare, False, 38)):
        start, end = pos, pos + len(arr)
        sl, el = (start + 2000, end - 2000) if loop else (start, end)
        shdr += struct.pack("<20sIIIIIBbHH", _n(name), start, end, sl, el, sr, root, 0, 0, 1)
        parts.append(arr.tobytes() + b"\0" * 92)
        pos = end + 46
    shdr += struct.pack("<20sIIIIIBbHH", _n("EOS"), 0, 0, 0, 0, 0, 0, 0, 0, 0)
    smpl = b"".join(parts)

    # instruments: 0 = looped sine (all keys), 1 = tiny kit (kick on 36, snare on 38)
    ibag, igen = [], []

    def zone(gens):
        ibag.append((len(igen), 0))
        igen.extend(gens)

    inst_bag_start = [0]
    zone([(54, 1), (53, 0)])                           # loop on, sample 0
    inst_bag_start.append(len(ibag))
    zone([(43, 36 | (36 << 8)), (53, 1)])
    zone([(43, 38 | (38 << 8)), (53, 2)])
    inst_bag_start.append(len(ibag))
    ibag.append((len(igen), 0))
    inst = b"".join(struct.pack("<20sH", _n(n), b) for n, b in zip(("Sine Inst", "Test Kit Inst", "EOI"), inst_bag_start))
    ibag_b = b"".join(struct.pack("<HH", *b) for b in ibag)
    igen_b = b"".join(struct.pack("<Hh", op, v if v < 32768 else v - 65536) for op, v in igen) + struct.pack("<Hh", 0, 0)
    pbag = struct.pack("<HH", 0, 0) + struct.pack("<HH", 1, 0) + struct.pack("<HH", 2, 0)
    pgen = struct.pack("<Hh", 41, 0) + struct.pack("<Hh", 41, 1) + struct.pack("<Hh", 0, 0)
    phdr = (struct.pack("<20sHHHIII", _n("Test Sine"), 0, 0, 0, 0, 0, 0)
            + struct.pack("<20sHHHIII", _n("Test Kit"), 0, 128, 1, 0, 0, 0)
            + struct.pack("<20sHHHIII", _n("EOP"), 0, 0, 2, 0, 0, 0))
    mod0 = b"\0" * 10
    info = _list(b"INFO", _chunk(b"ifil", struct.pack("<HH", version, 1)), _chunk(b"INAM", b"Test Font\0"))
    sdta = _list(b"sdta", _chunk(b"smpl", smpl))
    pdta = _list(b"pdta", _chunk(b"phdr", phdr), _chunk(b"pbag", pbag), _chunk(b"pmod", mod0),
                 _chunk(b"pgen", pgen), _chunk(b"inst", inst), _chunk(b"ibag", ibag_b),
                 _chunk(b"imod", mod0), _chunk(b"igen", igen_b), _chunk(b"shdr", shdr))
    body = b"sfbk" + info + sdta + pdta
    return b"RIFF" + struct.pack("<I", len(body)) + body
