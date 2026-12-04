"""Minimal SoundFont 2 reader: just enough to play instruments with the sampler.

Reads the RIFF 'sfbk' structure, keeps the sample data memory-mapped (so a
300 MB piano costs almost no RAM until notes are played) and resolves a preset
into a flat list of "zones": key/velocity range, which sample, root key,
tuning, loop points, volume envelope, pan, attenuation, filter.

Not supported: SF3 (compressed samples), modulators, 24-bit extension (the top
16 bits are used), mod envelopes / LFOs.
"""
import numpy as np


class SF2Error(Exception):
    pass


# generator numbers we use
G_START, G_END, G_SLOOP, G_ELOOP = 0, 1, 2, 3
G_START_C, G_END_C, G_SLOOP_C, G_ELOOP_C = 4, 12, 45, 50
G_FC, G_Q, G_PAN = 8, 9, 17
G_DELAY, G_ATT, G_HOLD, G_DEC, G_SUS, G_REL = 33, 34, 35, 36, 37, 38
G_INST, G_KEYRANGE, G_VELRANGE = 41, 43, 44
G_ATTEN, G_COARSE, G_FINE, G_SAMPLE, G_MODE = 48, 51, 52, 53, 54
G_SCALE, G_EXCL, G_ROOT = 56, 57, 58

_RANGES = (G_KEYRANGE, G_VELRANGE)
_UNSIGNED = (G_INST, G_SAMPLE, G_MODE, G_EXCL)

_PHDR = np.dtype([("name", "S20"), ("preset", "<u2"), ("bank", "<u2"), ("bag", "<u2"),
                  ("lib", "<u4"), ("genre", "<u4"), ("morph", "<u4")])
_BAG = np.dtype([("gen", "<u2"), ("mod", "<u2")])
_GEN = np.dtype([("op", "<u2"), ("amt", "<i2")])
_INST = np.dtype([("name", "S20"), ("bag", "<u2")])
_SHDR = np.dtype([("name", "S20"), ("start", "<u4"), ("end", "<u4"), ("sl", "<u4"), ("el", "<u4"),
                  ("rate", "<u4"), ("pitch", "u1"), ("corr", "i1"), ("link", "<u2"), ("type", "<u2")])


def _name(raw):
    return bytes(raw).split(b"\0", 1)[0].decode("latin-1").strip()


def _sec(timecents):
    return 2.0 ** (max(-12000, min(8000, timecents)) / 1200.0)


class SF2:
    def __init__(self, path):
        self.path = str(path)
        self._read()

    # ------------------------------------------------------------- parsing
    def _read(self):
        with open(self.path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"sfbk":
                raise SF2Error("not a SoundFont 2 (.sf2) file")
            chunks = {}
            smpl = None
            end = 8 + int.from_bytes(head[4:8], "little")
            pos = 12
            while pos + 8 <= end:
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                cid, size = hdr[:4], int.from_bytes(hdr[4:], "little")
                if cid == b"LIST":
                    ltype = f.read(4)
                    sub, spos, lend = {}, pos + 12, pos + 8 + size
                    while spos + 8 <= lend:
                        f.seek(spos)
                        sh = f.read(8)
                        if len(sh) < 8:
                            break
                        sid, ssz = sh[:4], int.from_bytes(sh[4:], "little")
                        if ltype == b"sdta" and sid == b"smpl":
                            smpl = (spos + 8, ssz)
                        elif ltype in (b"pdta", b"INFO"):
                            sub[sid] = f.read(ssz)
                        spos += 8 + ssz + (ssz & 1)
                    chunks[ltype] = sub
                pos += 8 + size + (size & 1)
        info, pdta = chunks.get(b"INFO", {}), chunks.get(b"pdta", {})
        ifil = info.get(b"ifil")
        if ifil and int.from_bytes(ifil[:2], "little") >= 3:
            raise SF2Error("this is an SF3 (compressed) SoundFont, which isn't supported - "
                           "look for the .sf2 version")
        if smpl is None or b"shdr" not in pdta:
            raise SF2Error("SoundFont has no sample data")
        self.title = _name(info.get(b"INAM", b"").ljust(1, b"\0")) or ""
        n16 = smpl[1] // 2
        self.pcm = np.memmap(self.path, dtype="<i2", mode="r", offset=smpl[0], shape=(n16,))
        self.phdr = np.frombuffer(pdta[b"phdr"], _PHDR, count=len(pdta[b"phdr"]) // 38)
        self.pbag = np.frombuffer(pdta[b"pbag"], _BAG, count=len(pdta[b"pbag"]) // 4)
        self.pgen = np.frombuffer(pdta[b"pgen"], _GEN, count=len(pdta[b"pgen"]) // 4)
        self.inst = np.frombuffer(pdta[b"inst"], _INST, count=len(pdta[b"inst"]) // 22)
        self.ibag = np.frombuffer(pdta[b"ibag"], _BAG, count=len(pdta[b"ibag"]) // 4)
        self.igen = np.frombuffer(pdta[b"igen"], _GEN, count=len(pdta[b"igen"]) // 4)
        self.shdr = np.frombuffer(pdta[b"shdr"], _SHDR, count=len(pdta[b"shdr"]) // 46)

    # ------------------------------------------------------------- presets
    def presets(self):
        """[(index, bank, program, name)] for every real preset."""
        return [(i, int(p["bank"]), int(p["preset"]), _name(p["name"]))
                for i, p in enumerate(self.phdr[:-1])]

    def _zones(self, bags, gens, first, last, term):
        out, glob = [], {}
        for b in range(first, last):
            g0, g1 = int(bags["gen"][b]), int(bags["gen"][b + 1])
            d = {}
            for j in range(g0, g1):
                op, amt = int(gens["op"][j]), int(gens["amt"][j])
                if op in _RANGES:
                    d[op] = (amt & 0xFF, (amt >> 8) & 0xFF)
                elif op in _UNSIGNED:
                    d[op] = amt & 0xFFFF
                else:
                    d[op] = amt
            if term in d:
                out.append({**glob, **d})
            elif b == first:
                glob = d
        return out

    def zones(self, preset_index):
        """Flat zone list for one preset (dicts, see _combine)."""
        ph = self.phdr
        pzones = self._zones(self.pbag, self.pgen, int(ph[preset_index]["bag"]),
                             int(ph[preset_index + 1]["bag"]), G_INST)
        out = []
        for pg in pzones:
            ii = pg[G_INST]
            if ii >= len(self.inst) - 1:
                continue
            izones = self._zones(self.ibag, self.igen, int(self.inst[ii]["bag"]),
                                 int(self.inst[ii + 1]["bag"]), G_SAMPLE)
            for ig in izones:
                z = self._combine(pg, ig)
                if z:
                    out.append(z)
        return out

    def _combine(self, pg, ig):
        ik, pk = ig.get(G_KEYRANGE, (0, 127)), pg.get(G_KEYRANGE, (0, 127))
        iv, pv = ig.get(G_VELRANGE, (0, 127)), pg.get(G_VELRANGE, (0, 127))
        klo, khi = max(ik[0], pk[0]), min(ik[1], pk[1])
        vlo, vhi = max(iv[0], pv[0]), min(iv[1], pv[1])
        if klo > khi or vlo > vhi:
            return None
        sid = ig[G_SAMPLE]
        if sid >= len(self.shdr) - 1:
            return None
        h = self.shdr[sid]
        stype = int(h["type"])
        if stype & 0x8000:                       # ROM sample, no data here
            return None
        n = len(self.pcm)

        def add(op, default=0):
            return ig.get(op, default) + pg.get(op, 0)

        start = int(h["start"]) + ig.get(G_START, 0) + ig.get(G_START_C, 0) * 32768
        end = int(h["end"]) + ig.get(G_END, 0) + ig.get(G_END_C, 0) * 32768
        sl = int(h["sl"]) + ig.get(G_SLOOP, 0) + ig.get(G_SLOOP_C, 0) * 32768
        el = int(h["el"]) + ig.get(G_ELOOP, 0) + ig.get(G_ELOOP_C, 0) * 32768
        start, end = max(0, start), min(n, end)
        if end - start < 2:
            return None
        root = ig.get(G_ROOT, -1)
        if root < 0 or root > 127:
            root = int(h["pitch"]) if int(h["pitch"]) <= 127 else 60
        mode = ig.get(G_MODE, 0) & 3
        if mode == 2:
            mode = 0
        left, right = stype & 4, stype & 2
        pan = -0.5 if left else 0.5 if right else max(-0.5, min(0.5, add(G_PAN) / 1000.0))
        return dict(
            klo=klo, khi=khi, vlo=vlo, vhi=vhi, start=start, end=end,
            ls=sl - start, le=el - start, rate=int(h["rate"]) or 44100,
            root=root, cents=add(G_COARSE) * 100 + add(G_FINE) + int(h["corr"]),
            scale=ig.get(G_SCALE, 100) + pg.get(G_SCALE, 0),
            mode=mode, pan=pan, stereo=bool(left or right),
            atten=max(0, add(G_ATTEN)),
            fc=add(G_FC, 13500), q=add(G_Q),
            delay=_sec(add(G_DELAY, -12000)), att=_sec(add(G_ATT, -12000)),
            hold=_sec(add(G_HOLD, -12000)), dec=_sec(add(G_DEC, -12000)),
            sus=max(0, add(G_SUS)), rel=_sec(add(G_REL, -12000)),
            excl=ig.get(G_EXCL, 0), sample=_name(h["name"]))
