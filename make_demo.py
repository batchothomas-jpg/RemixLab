"""Fabrique une instrumentale de test (structure intro / A / B / A / outro).

Sert uniquement à vérifier que le pipeline tourne quand on n'a pas encore
de vrai fichier sous la main.
"""
import numpy as np
import soundfile as sf

SR = 44100
BPM = 100
BEAT = 60.0 / BPM
BAR = 4 * BEAT


def kick(n):
    t = np.arange(n) / SR
    f = 110 * np.exp(-t * 28) + 45
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 16)


def snare(n):
    t = np.arange(n) / SR
    rng = np.random.default_rng(0)
    return (rng.standard_normal(n) * np.exp(-t * 26) * 0.6
            + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30) * 0.3)


def hat(n):
    t = np.arange(n) / SR
    rng = np.random.default_rng(1)
    return rng.standard_normal(n) * np.exp(-t * 90) * 0.25


def chord(n, roots, bright=1.0):
    t = np.arange(n) / SR
    out = np.zeros(n)
    for i, f in enumerate(roots):
        for h, amp in ((1, 1.0), (2, 0.35 * bright), (3, 0.18 * bright)):
            out += np.sin(2 * np.pi * f * h * t + i) * amp / (h * len(roots))
    env = np.minimum(1.0, t * 8) * np.exp(-t * 0.7)
    return out * env * 0.35


def bar_of(kind, roots, bright):
    n = int(BAR * SR)
    out = np.zeros(n)
    nb = int(BEAT * SR)
    for b in range(4):
        s = b * nb
        if b in (0, 2) or (kind == "B" and b == 3):
            k = kick(nb); out[s:s + len(k)] += k * 0.9
        if b in (1, 3):
            sn = snare(nb); out[s:s + len(sn)] += sn * 0.7
        for eighth in range(2):
            hs = s + eighth * nb // 2
            h = hat(nb // 2)
            out[hs:hs + len(h)] += h * (0.8 if kind != "intro" else 0.3)
    out += chord(n, roots, bright)
    return out


A_CHORD = [130.81, 155.56, 196.00]   # do mineur
B_CHORD = [174.61, 220.00, 261.63]   # fa majeur

plan = ([("intro", A_CHORD, 0.4)] * 4 + [("A", A_CHORD, 1.0)] * 8
        + [("B", B_CHORD, 1.3)] * 8 + [("A", A_CHORD, 1.0)] * 8
        + [("intro", A_CHORD, 0.4)] * 4)

song = np.concatenate([bar_of(k, r, b) for k, r, b in plan])
song = song / np.max(np.abs(song)) * 0.89
sf.write("demo_instrumental.wav", np.stack([song, song], axis=1), SR)
print(f"demo_instrumental.wav — {len(song)/SR:.1f}s, {len(plan)} mesures @ {BPM} BPM")
