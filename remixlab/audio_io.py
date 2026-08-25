"""Chargement / sauvegarde audio, et utilitaires de fondu.

Tout le reste du projet manipule des tableaux numpy de forme (n_channels, n_samples),
en float32, dans l'intervalle [-1, 1]. Le mono est donc (1, n).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import soundfile as sf

DEFAULT_SR = 44100


@dataclass
class Audio:
    """Un buffer audio + sa fréquence d'échantillonnage."""

    data: np.ndarray  # (channels, samples) float32
    sr: int = DEFAULT_SR

    # -- propriétés pratiques -------------------------------------------------
    @property
    def channels(self) -> int:
        return self.data.shape[0]

    @property
    def n_samples(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        return self.n_samples / self.sr

    # -- conversions ----------------------------------------------------------
    def mono(self) -> np.ndarray:
        """Version mono 1-D, utilisée par l'analyse."""
        return self.data.mean(axis=0)

    def to_stereo(self) -> "Audio":
        if self.channels == 2:
            return self
        if self.channels == 1:
            return Audio(np.repeat(self.data, 2, axis=0), self.sr)
        return Audio(self.data[:2], self.sr)

    def slice_samples(self, start: int, end: int) -> "Audio":
        start = max(0, int(start))
        end = min(self.n_samples, int(end))
        if end <= start:
            return Audio(np.zeros((self.channels, 0), dtype=np.float32), self.sr)
        return Audio(self.data[:, start:end].copy(), self.sr)

    def slice_seconds(self, start: float, end: float) -> "Audio":
        return self.slice_samples(round(start * self.sr), round(end * self.sr))

    def copy(self) -> "Audio":
        return Audio(self.data.copy(), self.sr)


# ---------------------------------------------------------------------------
# Entrées / sorties
# ---------------------------------------------------------------------------

_FFMPEG_ONLY = {".m4a", ".aac", ".wma", ".opus", ".webm", ".mp4", ".mkv"}


def load(path: str, sr: int = DEFAULT_SR, mono: bool = False) -> Audio:
    """Charge n'importe quel fichier audio courant.

    soundfile gère wav/flac/ogg/mp3 ; pour le reste on passe par ffmpeg, qui est
    de toute façon nécessaire au projet.
    """
    ext = os.path.splitext(path)[1].lower()
    data = None
    file_sr = sr

    if ext not in _FFMPEG_ONLY:
        try:
            data, file_sr = sf.read(path, dtype="float32", always_2d=True)
            data = data.T  # soundfile rend (samples, channels)
        except Exception:
            data = None

    if data is None:
        data, file_sr = _load_via_ffmpeg(path, sr)

    if file_sr != sr:
        data = _resample(data, file_sr, sr)

    if mono:
        data = data.mean(axis=0, keepdims=True)

    return Audio(np.ascontiguousarray(data.astype(np.float32)), sr)


def _load_via_ffmpeg(path: str, sr: int) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "decoded.wav")
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-i", path, "-ar", str(sr), "-c:a", "pcm_f32le", wav,
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except FileNotFoundError as exc:  # pragma: no cover
            raise RuntimeError(
                "ffmpeg est introuvable. Installe-le (winget install Gyan.FFmpeg) "
                "puis relance : il est requis pour lire les .m4a/.aac et pour "
                "exporter en mp3."
            ) from exc
        except subprocess.CalledProcessError as exc:  # pragma: no cover
            raise RuntimeError(
                f"ffmpeg n'a pas pu décoder {os.path.basename(path)} :\n"
                f"{exc.stderr.decode('utf-8', 'replace')[-500:]}"
            ) from exc
        data, file_sr = sf.read(wav, dtype="float32", always_2d=True)
        return data.T, file_sr


def _resample(data: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    import librosa

    return librosa.resample(data, orig_sr=sr_in, target_sr=sr_out, res_type="soxr_hq")


def save(audio: Audio, path: str, normalize_peak: float | None = -1.0) -> str:
    """Écrit un fichier. .mp3 passe par ffmpeg, tout le reste par soundfile."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    data = audio.data
    if normalize_peak is not None:
        data = normalize(data, peak_db=normalize_peak)

    ext = os.path.splitext(path)[1].lower()
    if ext == ".mp3":
        wav_path = path[:-4] + ".__tmp.wav"
        sf.write(wav_path, data.T, audio.sr, subtype="FLOAT")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", wav_path,
             "-c:a", "libmp3lame", "-b:a", "320k", path],
            check=True, capture_output=True,
        )
        os.remove(wav_path)
    else:
        sf.write(path, data.T, audio.sr, subtype="PCM_24" if ext == ".wav" else None)
    return path


# ---------------------------------------------------------------------------
# Gain, fondus, assemblage
# ---------------------------------------------------------------------------

def normalize(data: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak < 1e-9:
        return data
    target = 10 ** (peak_db / 20.0)
    return (data * (target / peak)).astype(np.float32)


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20.0))


def fade(audio: Audio, fade_in: float = 0.0, fade_out: float = 0.0,
         shape: str = "equal_power") -> Audio:
    """Applique un fondu d'entrée et/ou de sortie, en secondes."""
    out = audio.data.copy()
    n = out.shape[1]

    for seconds, is_in in ((fade_in, True), (fade_out, False)):
        length = min(int(seconds * audio.sr), n)
        if length <= 1:
            continue
        ramp = np.linspace(0.0, 1.0, length, dtype=np.float32)
        if shape == "equal_power":
            ramp = np.sin(ramp * np.pi / 2).astype(np.float32)
        if is_in:
            out[:, :length] *= ramp
        else:
            out[:, n - length:] *= ramp[::-1]

    return Audio(out, audio.sr)


def concat(chunks: list[Audio], crossfade: float = 0.0) -> Audio:
    """Concatène des morceaux, avec un crossfade à puissance constante.

    Le crossfade évite les clics aux points de coupe. À 20 ms il reste
    inaudible sur des coupes déjà calées sur la grille rythmique.
    """
    chunks = [c for c in chunks if c.n_samples > 0]
    if not chunks:
        return Audio(np.zeros((2, 0), dtype=np.float32), DEFAULT_SR)

    sr = chunks[0].sr
    channels = max(c.channels for c in chunks)
    chunks = [_match_channels(c, channels) for c in chunks]

    xf = int(max(0.0, crossfade) * sr)
    if xf == 0:
        return Audio(np.concatenate([c.data for c in chunks], axis=1), sr)

    out = chunks[0].data.copy()
    for nxt in chunks[1:]:
        n = min(xf, out.shape[1], nxt.n_samples)
        if n <= 1:
            out = np.concatenate([out, nxt.data], axis=1)
            continue
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        fade_in = np.sin(ramp * np.pi / 2).astype(np.float32)
        fade_out = np.cos(ramp * np.pi / 2).astype(np.float32)
        head = out[:, :-n]
        tail = out[:, -n:] * fade_out + nxt.data[:, :n] * fade_in
        out = np.concatenate([head, tail, nxt.data[:, n:]], axis=1)

    return Audio(out.astype(np.float32), sr)


def mix(layers: list[Audio], gains_db: list[float] | None = None) -> Audio:
    """Superpose plusieurs pistes de longueurs éventuellement différentes."""
    layers = [l for l in layers if l.n_samples > 0]
    if not layers:
        return Audio(np.zeros((2, 0), dtype=np.float32), DEFAULT_SR)

    sr = layers[0].sr
    channels = max(l.channels for l in layers)
    length = max(l.n_samples for l in layers)
    gains = gains_db or [0.0] * len(layers)

    out = np.zeros((channels, length), dtype=np.float32)
    for layer, gain_db in zip(layers, gains):
        buf = _match_channels(layer, channels).data
        out[:, : buf.shape[1]] += buf * db_to_gain(gain_db)
    return Audio(out, sr)


def _match_channels(audio: Audio, channels: int) -> Audio:
    if audio.channels == channels:
        return audio
    if audio.channels == 1:
        return Audio(np.repeat(audio.data, channels, axis=0), audio.sr)
    if audio.channels > channels:
        return Audio(audio.data[:channels], audio.sr)
    pad = np.repeat(audio.data[-1:], channels - audio.channels, axis=0)
    return Audio(np.concatenate([audio.data, pad], axis=0), audio.sr)
