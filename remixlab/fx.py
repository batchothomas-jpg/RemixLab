"""Effets de traitement — la partie « changer le style » qui ne coûte rien.

Une bonne moitié de ce qui fait le style d'une prod n'est pas dans les notes
mais dans le traitement : la bande passante, la saturation, le pompage, la
réverbération, la largeur stéréo. Ces fonctions sont instantanées sur CPU et
suffisent souvent à faire passer une instru d'un univers à un autre — sans
modèle génératif, donc sans GPU et sans attente.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .audio_io import Audio, db_to_gain


# ---------------------------------------------------------------------------
# Filtres
# ---------------------------------------------------------------------------

def lowpass(audio: Audio, cutoff_hz: float, order: int = 4) -> Audio:
    """Coupe le haut du spectre. 12 kHz = léger, 4 kHz = radio, 2 kHz = lo-fi."""
    return _butter(audio, cutoff_hz, "low", order)


def highpass(audio: Audio, cutoff_hz: float, order: int = 4) -> Audio:
    """Coupe le bas. Utile pour dégager la place au kick, ou faire un « téléphone »."""
    return _butter(audio, cutoff_hz, "high", order)


def _butter(audio: Audio, cutoff_hz: float, kind: str, order: int) -> Audio:
    nyquist = audio.sr / 2.0
    normalized = float(np.clip(cutoff_hz / nyquist, 1e-4, 0.999))
    sos = signal.butter(order, normalized, btype=kind, output="sos")
    filtered = signal.sosfiltfilt(sos, audio.data, axis=1)
    return Audio(filtered.astype(np.float32), audio.sr)


def tilt(audio: Audio, low_gain_db: float = 0.0, high_gain_db: float = 0.0,
         pivot_hz: float = 700.0) -> Audio:
    """Égaliseur deux bandes : bascule l'équilibre grave / aigu.

    +3 dB de grave et -3 dB d'aigu suffisent à assombrir une prod trop nette.
    """
    sos = signal.butter(2, np.clip(pivot_hz / (audio.sr / 2), 1e-4, 0.999),
                        btype="low", output="sos")
    low = signal.sosfiltfilt(sos, audio.data, axis=1)
    high = audio.data - low
    out = low * db_to_gain(low_gain_db) + high * db_to_gain(high_gain_db)
    return Audio(out.astype(np.float32), audio.sr)


# ---------------------------------------------------------------------------
# Distorsion et quantification
# ---------------------------------------------------------------------------

def saturate(audio: Audio, drive_db: float = 6.0, mix: float = 1.0) -> Audio:
    """Saturation douce (tanh) : épaissit et colle le mix, à la manière d'une bande.

    Le gain de sortie compense le gain d'entrée, pour que le niveau perçu ne
    saute pas quand on tourne le bouton.
    """
    drive = db_to_gain(drive_db)
    wet = np.tanh(audio.data * drive) / np.tanh(drive)
    out = audio.data * (1 - mix) + wet * mix
    return Audio(out.astype(np.float32), audio.sr)


def bitcrush(audio: Audio, bits: int = 10, downsample: int = 1) -> Audio:
    """Réduction de résolution et/ou de fréquence d'échantillonnage.

    bits=8 et downsample=3 donnent la texture « sampler 12 bits » des prods
    boom bap ; bits=12, downsample=1 se contente d'ajouter un léger grain.
    """
    levels = float(2 ** max(1, int(bits)))
    out = np.round(audio.data * levels) / levels

    factor = max(1, int(downsample))
    if factor > 1:
        held = out[:, ::factor]
        out = np.repeat(held, factor, axis=1)[:, : audio.n_samples]
        if out.shape[1] < audio.n_samples:  # np.repeat peut rendre un sample de moins
            pad = np.repeat(out[:, -1:], audio.n_samples - out.shape[1], axis=1)
            out = np.concatenate([out, pad], axis=1)

    return Audio(out.astype(np.float32), audio.sr)


# ---------------------------------------------------------------------------
# Modulation
# ---------------------------------------------------------------------------

def wow_flutter(audio: Audio, depth_ms: float = 2.5, rate_hz: float = 0.6,
                seed: int = 0) -> Audio:
    """Instabilité de vitesse type cassette / vinyle.

    On module un retard fractionnaire par un LFO lent (le « wow ») auquel se
    superpose un bruit filtré (le « flutter »), puis on relit par interpolation
    linéaire. C'est ce détail qui distingue un sample lo-fi d'un simple filtre.
    """
    if depth_ms <= 0:
        return audio

    n = audio.n_samples
    t = np.arange(n) / audio.sr
    rng = np.random.default_rng(seed)

    lfo = np.sin(2 * np.pi * rate_hz * t)
    noise = rng.standard_normal(n)
    sos = signal.butter(2, min(8.0 / (audio.sr / 2), 0.999), btype="low", output="sos")
    flutter = signal.sosfilt(sos, noise)
    peak = np.max(np.abs(flutter)) or 1.0
    flutter = flutter / peak

    depth = depth_ms * audio.sr / 1000.0
    delay = depth * (0.75 * lfo + 0.25 * flutter)
    positions = np.clip(np.arange(n) - delay, 0, n - 1)

    base = np.floor(positions).astype(np.int64)
    frac = (positions - base).astype(np.float32)
    nxt = np.minimum(base + 1, n - 1)

    out = np.empty_like(audio.data)
    for c in range(audio.channels):
        channel = audio.data[c]
        out[c] = channel[base] * (1 - frac) + channel[nxt] * frac
    return Audio(out.astype(np.float32), audio.sr)


def sidechain(audio: Audio, bpm: float, depth: float = 0.6,
              beats_per_pump: float = 1.0, attack_ms: float = 5.0,
              release_ratio: float = 0.85) -> Audio:
    """Pompage synchronisé au tempo, sans avoir besoin d'un vrai kick.

    `depth` 0.6 creuse de 60 % sur l'attaque. `beats_per_pump=1` pompe à la
    noire (house, EDM) ; 0.5 pompe à la croche ; 2 donne un mouvement plus lent.
    """
    if depth <= 0 or bpm <= 0:
        return audio

    period = 60.0 / bpm * max(0.125, beats_per_pump)
    period_n = max(2, int(period * audio.sr))
    attack_n = max(1, int(attack_ms * audio.sr / 1000))
    release_n = max(2, int(period_n * release_ratio) - attack_n)

    shape = np.concatenate([
        np.linspace(1.0 - depth, 1.0 - depth, attack_n),
        1.0 - depth * np.exp(-np.linspace(0, 5, release_n)),
        np.ones(max(0, period_n - attack_n - release_n)),
    ])[:period_n]

    reps = int(np.ceil(audio.n_samples / period_n))
    envelope = np.tile(shape, reps)[: audio.n_samples].astype(np.float32)
    return Audio((audio.data * envelope).astype(np.float32), audio.sr)


# ---------------------------------------------------------------------------
# Espace
# ---------------------------------------------------------------------------

def reverb(audio: Audio, seconds: float = 1.6, mix: float = 0.22,
           damping: float = 0.35, predelay_ms: float = 20.0,
           seed: int = 7) -> Audio:
    """Réverbération par convolution avec une réponse impulsionnelle synthétique.

    L'IR est du bruit à décroissance exponentielle, filtré passe-bas pour
    simuler l'absorption de l'air et des matériaux (`damping`), et décorrélé
    entre les deux canaux pour rester large.
    """
    if mix <= 0 or seconds <= 0:
        return audio

    stereo = audio.to_stereo()
    n = int(seconds * audio.sr)
    rng = np.random.default_rng(seed)
    decay = np.exp(-np.linspace(0, 6, n)).astype(np.float32)

    cutoff = float(np.clip(1.0 - damping, 0.05, 0.99)) * (audio.sr / 2) * 0.8
    sos = signal.butter(2, cutoff / (audio.sr / 2), btype="low", output="sos")

    predelay = int(predelay_ms * audio.sr / 1000)
    wet = np.zeros_like(stereo.data)
    for c in range(2):
        ir = signal.sosfilt(sos, rng.standard_normal(n) * decay)
        ir = ir / (np.sqrt(np.sum(ir ** 2)) or 1.0)
        conv = signal.fftconvolve(stereo.data[c], ir, mode="full")[: stereo.n_samples]
        if predelay:
            conv = np.concatenate([np.zeros(predelay, dtype=np.float32),
                                   conv[:-predelay]])
        wet[c] = conv

    out = stereo.data * (1 - mix) + wet * mix
    return Audio(out.astype(np.float32), audio.sr)


def stereo_width(audio: Audio, width: float = 1.3, bass_mono_hz: float = 120.0
                 ) -> Audio:
    """Élargit (ou resserre) l'image stéréo en mid/side.

    Les graves restent mono sous `bass_mono_hz` : c'est la règle de base pour
    que le mix tienne sur une enceinte unique et en vinyle.
    """
    stereo = audio.to_stereo()
    left, right = stereo.data[0], stereo.data[1]
    mid = (left + right) / 2.0
    side = (left - right) / 2.0 * float(width)

    if bass_mono_hz > 0:
        sos = signal.butter(2, min(bass_mono_hz / (audio.sr / 2), 0.999),
                            btype="high", output="sos")
        side = signal.sosfiltfilt(sos, side)

    out = np.vstack([mid + side, mid - side])
    return Audio(out.astype(np.float32), audio.sr)


def vinyl_noise(audio: Audio, amount_db: float = -34.0, seed: int = 3) -> Audio:
    """Ajoute un souffle de vinyle : bruit rose léger + craquements épars."""
    if amount_db < -80:
        return audio

    rng = np.random.default_rng(seed)
    n = audio.n_samples
    white = rng.standard_normal(n)
    sos = signal.butter(1, min(1800 / (audio.sr / 2), 0.999), btype="low", output="sos")
    pink = signal.sosfilt(sos, white)
    pink = pink / (np.max(np.abs(pink)) or 1.0)

    crackle = np.zeros(n, dtype=np.float32)
    hits = rng.integers(0, max(1, n), size=max(1, n // (audio.sr // 3)))
    crackle[hits] = rng.standard_normal(len(hits)) * 0.5

    noise = (pink * 0.7 + crackle * 0.3) * db_to_gain(amount_db)
    out = audio.data + noise[None, :].astype(np.float32)
    return Audio(out.astype(np.float32), audio.sr)


# ---------------------------------------------------------------------------
# Dynamique de sortie
# ---------------------------------------------------------------------------

def limiter(audio: Audio, ceiling_db: float = -0.5, lookahead_ms: float = 5.0
            ) -> Audio:
    """Limiteur simple à lookahead : plafonne sans écrêter.

    On calcule l'enveloppe de crête, on en déduit le gain nécessaire, puis on
    lisse ce gain avec une fenêtre de la taille du lookahead — ce qui évite la
    distorsion d'un simple `clip`.
    """
    ceiling = db_to_gain(ceiling_db)
    peak = np.max(np.abs(audio.data), axis=0)
    if peak.size == 0 or peak.max() <= ceiling:
        return audio

    window = max(3, int(lookahead_ms * audio.sr / 1000) | 1)
    required = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9))
    smoothed = _running_min(required, window)
    kernel = np.hanning(window)
    kernel = kernel / kernel.sum()
    gain = np.convolve(smoothed, kernel, mode="same").astype(np.float32)

    return Audio((audio.data * gain).astype(np.float32), audio.sr)


def _running_min(values: np.ndarray, window: int) -> np.ndarray:
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    strided = np.lib.stride_tricks.sliding_window_view(padded, window)
    return strided.min(axis=1)[: len(values)]
