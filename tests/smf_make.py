"""Tiny Standard MIDI File writer for tests."""
import struct


def vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def track(events, name=None, tempo_bpm=None, sig=None, end=True):
    """events: [(tick, 'on'|'off', pitch, vel?, channel?)] in any order."""
    body = b""
    if name:
        body += vlq(0) + b"\xff\x03" + vlq(len(name)) + name.encode()
    if tempo_bpm:
        us = int(round(60_000_000 / tempo_bpm))
        body += vlq(0) + b"\xff\x51\x03" + us.to_bytes(3, "big")
    if sig:
        body += vlq(0) + b"\xff\x58\x04" + bytes([sig[0], sig[1], 24, 8])
    last = 0
    for ev in sorted(events, key=lambda e: (e[0], 0 if e[1] == "off" else 1)):
        t, kind, pitch = ev[0], ev[1], ev[2]
        vel = ev[3] if len(ev) > 3 else 90
        ch = ev[4] if len(ev) > 4 else 0
        body += vlq(t - last) + bytes([(0x90 if kind == "on" else 0x80) | ch, pitch, vel if kind == "on" else 0])
        last = t
    if end:
        body += vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(body)) + body


def smf(tracks, ppq=480, fmt=1):
    return b"MThd" + struct.pack(">IHHH", 6, fmt, len(tracks), ppq) + b"".join(tracks)


def notes(spec, ppq=480, ch=0, vel=90):
    """spec: [(start_beat, dur_beat, pitch)] -> events"""
    ev = []
    for s, d, p in spec:
        ev += [(int(s * ppq), "on", p, vel, ch), (int((s + d) * ppq), "off", p, 0, ch)]
    return ev
