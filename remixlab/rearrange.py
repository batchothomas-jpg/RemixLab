"""Réarrangement : couper, réordonner, boucler, retendre, transposer.

C'est le cœur « sans IA » de RemixLab. Tout est calé sur la grille de mesures
renvoyée par `analyze`, ce qui garantit que les coupes tombent juste.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import os

import numpy as np
import soundfile as sf

from .analyze import Analysis, Section
from .audio_io import Audio, concat, fade

_NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_ALIASES = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}


# ---------------------------------------------------------------------------
# Découpe
# ---------------------------------------------------------------------------

def slice_bars(audio: Audio, analysis: Analysis, start_bar: int,
               bars: int, tail: float = 0.12) -> Audio:
    """Extrait `bars` mesures à partir de `start_bar`.

    `tail` ajoute un court dépassement au-delà de la dernière mesure : il sert
    de matière au crossfade suivant, pour que la réverbération d'une caisse
    claire en fin de section ne soit pas tranchée net.
    """
    start = analysis.bar_time(start_bar)
    end = analysis.bar_time(start_bar + max(1, bars))
    return audio.slice_seconds(start, min(end + tail, audio.duration))


def take(audio: Audio, analysis: Analysis, section: Section | int,
         tail: float = 0.12) -> Audio:
    """Extrait une section entière, désignée par son objet ou son index."""
    if isinstance(section, int):
        section = analysis.sections[section]
    return slice_bars(audio, analysis, section.start_bar, section.bars, tail)


# ---------------------------------------------------------------------------
# Le plan d'arrangement
# ---------------------------------------------------------------------------

_PLAN_TOKEN = re.compile(
    r"^(?P<what>[A-Za-z]+|\d+(?:-\d+)?)(?:\s*[x*]\s*(?P<times>\d+))?$"
)


def parse_plan(plan: str, analysis: Analysis) -> list[tuple[int, int]]:
    """Traduit un plan écrit à la main en liste de (mesure_de_départ, mesures).

    Trois écritures acceptées, mélangeables, séparées par des espaces ou des
    virgules :

        "A B A B"        des étiquettes de section
        "A x2 B"         une section répétée
        "0-8 x2 16-24"   des plages de mesures explicites

    Une étiquette utilisée plusieurs fois renvoie à la première section qui la
    porte, ce qui permet d'écrire "A B A" même si le morceau ne contient qu'un
    seul A d'origine.
    """
    out: list[tuple[int, int]] = []
    tokens = [t for t in re.split(r"[,\s]+", plan.strip()) if t]

    # "A x2" arrive en deux tokens ; on les recolle avant de parser.
    merged: list[str] = []
    for token in tokens:
        if re.fullmatch(r"[x*]\d+", token, flags=re.I) and merged:
            merged[-1] += token
        else:
            merged.append(token)

    for token in merged:
        match = _PLAN_TOKEN.match(token)
        if not match:
            raise ValueError(
                f"Élément de plan incompris : « {token} ». "
                "Attendu : une lettre de section (A), une répétition (A x2) "
                "ou une plage de mesures (16-24)."
            )
        what = match.group("what")
        times = int(match.group("times") or 1)

        if what[0].isdigit():
            if "-" in what:
                a, b = (int(v) for v in what.split("-"))
                start_bar, bars = a, max(1, b - a)
            else:
                start_bar, bars = int(what), 4
        else:
            label = what.upper()
            matches = analysis.section_by_label(label)
            if not matches:
                available = sorted({s.label for s in analysis.sections})
                raise ValueError(
                    f"Aucune section « {label} ». Disponibles : "
                    f"{', '.join(available)}."
                )
            section = matches[0]
            start_bar, bars = section.start_bar, section.bars

        out.extend([(start_bar, bars)] * times)
    return out


def rearrange(audio: Audio, analysis: Analysis, plan: str | list[tuple[int, int]],
              crossfade: float = 0.02, fade_in: float = 0.01,
              fade_out: float = 0.6) -> Audio:
    """Reconstruit le morceau selon un plan.

    >>> rearrange(audio, analysis, "A A B A")      # structure pop classique
    >>> rearrange(audio, analysis, "B x4")         # on ne garde que le refrain
    >>> rearrange(audio, analysis, "0-8 32-40 8-16")
    """
    blocks = parse_plan(plan, analysis) if isinstance(plan, str) else list(plan)
    if not blocks:
        raise ValueError("Le plan est vide.")

    chunks = [slice_bars(audio, analysis, start, bars) for start, bars in blocks]
    chunks = [c for c in chunks if c.n_samples > 0]
    if not chunks:
        raise ValueError("Le plan ne sélectionne aucun audio (mesures hors du morceau ?).")

    out = concat(chunks, crossfade=crossfade)
    return fade(out, fade_in=fade_in, fade_out=fade_out)


# ---------------------------------------------------------------------------
# Tempo et hauteur
# ---------------------------------------------------------------------------

def _has_rubberband() -> bool:
    return shutil.which("rubberband") is not None


def _rubberband(audio: Audio, rate: float = 1.0, semitones: float = 0.0) -> Audio:
    """Passe par le binaire Rubber Band : meilleure qualité sur les transitoires."""
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.wav")
        dst = os.path.join(tmp, "out.wav")
        sf.write(src, audio.data.T, audio.sr, subtype="FLOAT")
        cmd = ["rubberband", "--quiet", "--fine"]
        if abs(rate - 1.0) > 1e-6:
            cmd += ["--tempo", f"{rate:.6f}"]
        if abs(semitones) > 1e-6:
            cmd += ["--pitch", f"{semitones:.6f}"]
        cmd += [src, dst]
        subprocess.run(cmd, check=True, capture_output=True)
        data, sr = sf.read(dst, dtype="float32", always_2d=True)
    return Audio(np.ascontiguousarray(data.T), sr)


def time_stretch(audio: Audio, rate: float) -> Audio:
    """Change la vitesse sans changer la hauteur. rate > 1 accélère."""
    if abs(rate - 1.0) < 1e-4:
        return audio
    if _has_rubberband():
        return _rubberband(audio, rate=rate)

    import librosa

    # Le vocodeur de phase de librosa utilise une fenêtre de 2048 samples par
    # défaut. Sur les fragments courts manipulés par `swing` (quelques dizaines
    # de millisecondes) cette fenêtre dépasse le signal : on la réduit à la
    # puissance de deux qui tient dedans.
    n_fft = 2048
    if audio.n_samples < n_fft:
        n_fft = max(64, 1 << (max(audio.n_samples, 64).bit_length() - 1))

    stretched = np.vstack([
        librosa.effects.time_stretch(np.ascontiguousarray(ch), rate=rate,
                                     n_fft=n_fft, hop_length=n_fft // 4)
        for ch in audio.data
    ])
    return Audio(stretched.astype(np.float32), audio.sr)


def pitch_shift(audio: Audio, semitones: float) -> Audio:
    """Transpose sans changer la durée."""
    if abs(semitones) < 1e-4:
        return audio
    if _has_rubberband():
        return _rubberband(audio, semitones=semitones)

    import librosa

    shifted = np.vstack([
        librosa.effects.pitch_shift(np.ascontiguousarray(ch), sr=audio.sr,
                                    n_steps=semitones)
        for ch in audio.data
    ])
    return Audio(shifted.astype(np.float32), audio.sr)


def retempo(audio: Audio, from_bpm: float, to_bpm: float,
            max_ratio: float = 2.0) -> Audio:
    """Passe le morceau d'un tempo à un autre.

    Au-delà de ±25 % l'étirement s'entend ; on prévient plutôt que de rendre
    silencieusement un résultat inutilisable. Au-delà de `max_ratio` on refuse.
    """
    if from_bpm <= 0 or to_bpm <= 0:
        raise ValueError("Les tempos doivent être positifs.")
    ratio = to_bpm / from_bpm
    if ratio > max_ratio or ratio < 1 / max_ratio:
        raise ValueError(
            f"Écart de tempo trop grand ({from_bpm:.0f} → {to_bpm:.0f} BPM). "
            f"Passe par un rapport simple (moitié / double) ou augmente max_ratio."
        )
    return time_stretch(audio, ratio)


def semitones_between(key_from: str, key_to: str) -> int:
    """Nombre de demi-tons entre deux tonalités, ramené dans [-6, +5].

    On garde le plus petit déplacement : transposer de +11 demi-tons plutôt que
    de -1 dénature inutilement les timbres.
    """
    a, b = _tonic_index(key_from), _tonic_index(key_to)
    if a is None or b is None:
        return 0
    delta = (b - a) % 12
    return delta - 12 if delta > 6 else delta


def transpose_to(audio: Audio, key_from: str, key_to: str) -> Audio:
    return pitch_shift(audio, semitones_between(key_from, key_to))


def _tonic_index(key: str) -> int | None:
    token = key.strip().split()[0].upper().replace("♯", "#").replace("♭", "B")
    token = _ALIASES.get(token, token)
    return _NOTES.index(token) if token in _NOTES else None


# ---------------------------------------------------------------------------
# Groove
# ---------------------------------------------------------------------------

def swing(audio: Audio, analysis: Analysis, amount: float = 0.33) -> Audio:
    """Décale les croches en contretemps pour donner un groove ternaire.

    `amount` va de 0 (rien) à 1 (triolet franc, feel « boom bap » / shuffle).
    On travaille par demi-temps : chaque croche paire est allongée, chaque
    croche impaire raccourcie d'autant, si bien que la durée totale ne bouge pas.

    Les fragments sont recollés bout à bout au sample près, sans crossfade :
    un crossfade grignoterait quelques millisecondes à chaque jonction et,
    multiplié par le nombre de croches, ferait dériver le tempo. Un micro-fondu
    de 1,5 ms appliqué *à l'intérieur* de chaque fragment suffit à supprimer
    les clics sans rien retirer à la durée.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount < 1e-3 or len(analysis.beats) < 2:
        return audio

    beat = 60.0 / analysis.tempo
    # 0.5 → binaire, 2/3 → triolet. On interpole entre les deux.
    ratio = 0.5 + (2.0 / 3.0 - 0.5) * amount

    chunks: list[Audio] = []
    beats = list(analysis.beats)
    if beats[0] > 0.01:
        chunks.append(audio.slice_seconds(0.0, beats[0]))

    for i, start in enumerate(beats):
        end = beats[i + 1] if i + 1 < len(beats) else start + beat
        if end > audio.duration:
            end = audio.duration
        if end - start < 1e-3:
            continue
        # On coupe au milieu du temps *réel* et non à une demi-noire théorique :
        # le suivi de tempo donne des temps d'espacement légèrement variable, et
        # une division fixe finirait par tomber en dehors du temps courant.
        span = end - start
        mid = start + span / 2.0
        first = audio.slice_seconds(start, mid)
        second = audio.slice_seconds(mid, end)
        chunks.append(_fit(first, span * ratio, audio.sr))
        chunks.append(_fit(second, span * (1 - ratio), audio.sr))

    if beats[-1] + beat < audio.duration:
        chunks.append(audio.slice_seconds(beats[-1] + beat, audio.duration))

    return concat([_deglitch(c) for c in chunks], crossfade=0.0)


def _fit(chunk: Audio, target_seconds: float, sr: int) -> Audio:
    """Étire un fragment pour qu'il dure exactement `target_seconds`.

    L'étirement temporel ne tombe jamais au sample près : on complète ou on
    rogne la différence après coup, pour que la somme des fragments reconstitue
    exactement la durée d'origine.
    """
    target_n = int(round(target_seconds * sr))
    if target_n <= 0:
        return chunk
    if chunk.n_samples == 0:
        # Un fragment vide doit tout de même occuper sa place, sans quoi la
        # somme des fragments serait plus courte que le morceau d'origine.
        channels = max(1, chunk.channels)
        return Audio(np.zeros((channels, target_n), dtype=np.float32), sr)

    rate = chunk.n_samples / target_n
    out = chunk if abs(rate - 1.0) < 0.005 else time_stretch(chunk, rate)

    if out.n_samples > target_n:
        return Audio(out.data[:, :target_n], out.sr)
    if out.n_samples < target_n:
        pad = np.zeros((out.channels, target_n - out.n_samples), dtype=np.float32)
        return Audio(np.concatenate([out.data, pad], axis=1), out.sr)
    return out


def _deglitch(chunk: Audio, milliseconds: float = 1.5) -> Audio:
    """Micro-fondu aux deux bouts, sans changer la longueur."""
    n = int(milliseconds * chunk.sr / 1000)
    if chunk.n_samples < 2 * n or n < 2:
        return chunk
    out = chunk.data.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:, :n] *= ramp
    out[:, -n:] *= ramp[::-1]
    return Audio(out, chunk.sr)


# ---------------------------------------------------------------------------
# Raccourcis d'usage courant
# ---------------------------------------------------------------------------

def loop_section(audio: Audio, analysis: Analysis, section: Section | int,
                 times: int = 4, crossfade: float = 0.02) -> Audio:
    """Boucle une section — utile pour fabriquer un fond de 2 minutes."""
    block = take(audio, analysis, section)
    return concat([block] * max(1, times), crossfade=crossfade)


def extend_to(audio: Audio, analysis: Analysis, seconds: float,
              label: str | None = None, crossfade: float = 0.02) -> Audio:
    """Rallonge le morceau jusqu'à une durée cible en bouclant une section.

    Par défaut on boucle la section la plus énergique, qui est presque toujours
    celle qui supporte le mieux la répétition.
    """
    if not analysis.sections:
        return audio
    if label:
        candidates = analysis.section_by_label(label)
        section = candidates[0] if candidates else analysis.sections[0]
    else:
        section = max(analysis.sections, key=lambda s: s.energy)

    block = take(audio, analysis, section)
    if block.duration <= 0.1:
        return audio
    repeats = max(1, int(np.ceil(seconds / block.duration)))
    looped = concat([block] * repeats, crossfade=crossfade)
    return fade(looped.slice_seconds(0, seconds), fade_out=1.5)
