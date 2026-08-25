"""Analyse musicale d'une instrumentale.

On en tire tout ce dont le réarrangement a besoin :
    - le tempo et la grille de temps,
    - la position des premiers temps de mesure (downbeats),
    - la tonalité,
    - un découpage en sections, avec des étiquettes A/B/C qui repèrent les
      répétitions (les deux refrains reçoivent la même lettre).

Aucun modèle lourd ici : uniquement librosa + numpy, donc ça tourne en une
poignée de secondes sur CPU, quelle que soit la carte graphique.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field

import numpy as np

from .audio_io import Audio, load

# Profils de Krumhansl-Kessler : le poids perceptif de chacun des 12 degrés
# dans une tonalité majeure et dans une tonalité mineure.
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)
_NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass
class Section:
    """Une section musicale, exprimée à la fois en temps et en mesures."""

    index: int
    label: str          # "A", "B", "C"… — même lettre = matériau similaire
    start: float        # secondes
    end: float
    start_bar: int      # numéro de mesure (0 = première mesure détectée)
    bars: int           # longueur en mesures
    energy: float       # RMS moyen, normalisé sur le morceau (0-1)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def describe(self) -> str:
        return (f"[{self.index}] {self.label}  "
                f"{self.start:6.2f}s → {self.end:6.2f}s  "
                f"({self.bars} mesures, énergie {self.energy:.2f})")


@dataclass
class Analysis:
    """Le résultat complet de l'analyse d'un fichier."""

    path: str
    sr: int
    duration: float
    tempo: float
    key: str
    key_confidence: float
    beats: list[float] = field(default_factory=list)      # secondes
    downbeats: list[float] = field(default_factory=list)  # secondes
    beats_per_bar: int = 4
    sections: list[Section] = field(default_factory=list)

    # -- accès pratique -------------------------------------------------------
    @property
    def bar_duration(self) -> float:
        return self.beats_per_bar * 60.0 / self.tempo

    def bar_time(self, bar: int) -> float:
        """Position en secondes du début d'une mesure, extrapolée si besoin."""
        if not self.downbeats:
            return bar * self.bar_duration
        if 0 <= bar < len(self.downbeats):
            return self.downbeats[bar]
        if bar < 0:
            return max(0.0, self.downbeats[0] + bar * self.bar_duration)
        overshoot = bar - (len(self.downbeats) - 1)
        return self.downbeats[-1] + overshoot * self.bar_duration

    def snap_to_bar(self, t: float) -> float:
        """Ramène un instant sur le downbeat le plus proche."""
        if not self.downbeats:
            return round(t / self.bar_duration) * self.bar_duration
        grid = np.asarray(self.downbeats)
        return float(grid[int(np.argmin(np.abs(grid - t)))])

    def rescaled(self, rate: float) -> "Analysis":
        """Grille d'analyse après un changement de tempo de facteur `rate`.

        Un étirement temporel est une multiplication du temps : toutes les
        positions se divisent par le même facteur. Recalculer la grille comme
        ceci est exact et instantané, là où une ré-analyse complète coûterait
        plusieurs secondes de CQT pour un résultat identique.
        """
        if rate <= 0:
            raise ValueError("Le facteur d'étirement doit être positif.")
        return Analysis(
            path=self.path, sr=self.sr,
            duration=self.duration / rate,
            tempo=self.tempo * rate,
            key=self.key, key_confidence=self.key_confidence,
            beats=[b / rate for b in self.beats],
            downbeats=[b / rate for b in self.downbeats],
            beats_per_bar=self.beats_per_bar,
            sections=[
                Section(s.index, s.label, s.start / rate, s.end / rate,
                        s.start_bar, s.bars, s.energy)
                for s in self.sections
            ],
        )

    def section_by_label(self, label: str) -> list[Section]:
        return [s for s in self.sections if s.label == label.upper()]

    def summary(self) -> str:
        lines = [
            f"Fichier      : {self.path}",
            f"Durée        : {self.duration:.1f}s",
            f"Tempo        : {self.tempo:.1f} BPM  ({self.beats_per_bar}/4, "
            f"{len(self.downbeats)} mesures)",
            f"Tonalité     : {self.key}  (confiance {self.key_confidence:.0%})",
            f"Sections     : {len(self.sections)}",
        ]
        lines += ["  " + s.describe() for s in self.sections]
        lines.append(
            "  Plan détecté : " + " ".join(s.label for s in self.sections)
        )
        return "\n".join(lines)

    def to_json(self) -> str:
        payload = asdict(self)
        payload["beats"] = [round(b, 4) for b in self.beats]
        payload["downbeats"] = [round(b, 4) for b in self.downbeats]
        return json.dumps(payload, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Analyse
# ---------------------------------------------------------------------------

def analyze(source: str | Audio, beats_per_bar: int = 4,
            target_section_bars: int = 8) -> Analysis:
    """Analyse un fichier (ou un buffer déjà chargé) et renvoie une `Analysis`.

    `target_section_bars` pilote la finesse du découpage : 8 donne des sections
    de la taille d'un couplet, 4 découpe plus fin, 16 plus grossièrement.
    """
    import librosa

    audio = load(source) if isinstance(source, str) else source
    path = source if isinstance(source, str) else "<buffer>"
    y = audio.mono()
    sr = audio.sr

    if y.size < sr:  # moins d'une seconde : rien d'exploitable
        raise ValueError("L'audio est trop court pour être analysé (< 1 s).")

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, trim=False, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    if not np.isfinite(tempo) or tempo <= 0:
        tempo = 120.0
    beats = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    downbeats, beats_per_bar = _find_downbeats(
        beats, beat_frames, onset_env, beats_per_bar
    )

    key, key_conf = _detect_key(y, sr)
    sections = _segment(y, sr, beats, downbeats, beats_per_bar,
                        tempo, target_section_bars)

    return Analysis(
        path=path,
        sr=sr,
        duration=audio.duration,
        tempo=tempo,
        key=key,
        key_confidence=key_conf,
        beats=beats,
        downbeats=downbeats,
        beats_per_bar=beats_per_bar,
        sections=sections,
    )


def _find_downbeats(beats: list[float], beat_frames: np.ndarray,
                    onset_env: np.ndarray, beats_per_bar: int
                    ) -> tuple[list[float], int]:
    """Trouve quel temps est le « 1 » de la mesure.

    Idée : le premier temps de mesure porte statistiquement plus d'énergie
    d'attaque que les autres. On teste les `beats_per_bar` phases possibles et
    on garde celle qui maximise l'énergie d'onset cumulée.
    """
    if len(beats) < beats_per_bar * 2:
        return list(beats[:1]), beats_per_bar

    strengths = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
    scores = [
        float(strengths[phase::beats_per_bar].mean())
        for phase in range(beats_per_bar)
    ]
    phase = int(np.argmax(scores))
    downbeats = list(np.asarray(beats)[phase::beats_per_bar])
    return downbeats, beats_per_bar


def _detect_key(y: np.ndarray, sr: int) -> tuple[str, float]:
    """Krumhansl-Schmuckler : on corrèle le chromagramme moyen aux 24 profils."""
    import librosa

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=36)
    profile = chroma.mean(axis=1)
    if profile.sum() < 1e-9:
        return "inconnue", 0.0
    profile = profile / profile.sum()

    scores: list[tuple[float, str]] = []
    for tonic in range(12):
        for name, template in (("maj", _MAJOR_PROFILE), ("min", _MINOR_PROFILE)):
            rotated = np.roll(template, tonic)
            rotated = rotated / rotated.sum()
            corr = float(np.corrcoef(profile, rotated)[0, 1])
            scores.append((corr, f"{_NOTES[tonic]} {name}"))

    scores.sort(reverse=True)
    best_score, best_key = scores[0]
    runner_up = scores[1][0]
    # La confiance mesure l'écart au second candidat : deux tonalités
    # ex aequo signifient que la détection n'apporte rien.
    confidence = float(np.clip((best_score - runner_up) * 4.0, 0.0, 1.0))
    return best_key, confidence


def _segment(y: np.ndarray, sr: int, beats: list[float], downbeats: list[float],
             beats_per_bar: int, tempo: float, target_section_bars: int
             ) -> list[Section]:
    """Découpe le morceau en sections et étiquette les répétitions."""
    import librosa

    duration = len(y) / sr
    if len(downbeats) < 3:
        return [Section(0, "A", 0.0, duration, 0,
                        max(1, round(duration / (beats_per_bar * 60 / tempo))), 1.0)]

    beat_frames = librosa.time_to_frames(beats, sr=sr)

    # Deux points de vue complémentaires : le timbre (MFCC) et l'harmonie
    # (chroma). Un changement de section se voit en général sur au moins un
    # des deux.
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    mfcc_sync = librosa.util.sync(mfcc, beat_frames, aggregate=np.mean)
    chroma_sync = librosa.util.sync(chroma, beat_frames, aggregate=np.mean)
    features = np.vstack([_zscore(mfcc_sync), _zscore(chroma_sync)])

    n_beats = features.shape[1]
    beats_per_section = max(1, target_section_bars * beats_per_bar)
    k = int(np.clip(round(n_beats / beats_per_section), 2, max(2, n_beats // 4)))

    try:
        bounds = librosa.segment.agglomerative(features, k)
    except Exception:
        bounds = np.linspace(0, n_beats - 1, k + 1).astype(int)

    bound_times = [float(beats[int(b)]) for b in bounds if int(b) < len(beats)]
    bound_times = sorted({0.0, *bound_times, duration})

    # On recale chaque frontière sur un downbeat : couper au milieu d'une
    # mesure s'entend immédiatement.
    grid = np.asarray(downbeats)
    snapped: list[float] = []
    for t in bound_times:
        if t <= downbeats[0]:
            snapped.append(0.0)
        elif t >= duration - 1e-6:
            snapped.append(duration)
        else:
            snapped.append(float(grid[int(np.argmin(np.abs(grid - t)))]))
    bound_times = sorted(set(snapped))

    bar_seconds = beats_per_bar * 60.0 / tempo
    min_len = bar_seconds * max(1, target_section_bars // 4)
    merged = [bound_times[0]]
    for t in bound_times[1:-1]:
        if t - merged[-1] >= min_len:
            merged.append(t)
    merged.append(bound_times[-1])
    if len(merged) < 2:
        merged = [0.0, duration]

    rms = librosa.feature.rms(y=y)[0]
    rms_max = float(rms.max()) or 1.0

    raw: list[tuple[float, float, np.ndarray, float]] = []
    for start, end in zip(merged[:-1], merged[1:]):
        if end - start < 0.2:
            continue
        s_frame, e_frame = librosa.time_to_frames([start, end], sr=sr)
        s_frame = int(np.clip(s_frame, 0, features.shape[1] - 1))
        seg_beats = [i for i, b in enumerate(beats) if start <= b < end]
        if seg_beats:
            vector = features[:, seg_beats[0]:seg_beats[-1] + 1].mean(axis=1)
        else:
            vector = features[:, s_frame]
        energy = float(rms[int(np.clip(s_frame, 0, len(rms) - 1)):
                           int(np.clip(e_frame, 1, len(rms)))].mean() / rms_max)
        raw.append((start, end, vector, energy))

    labels = _label_sections([v for _, _, v, _ in raw])

    sections: list[Section] = []
    for i, ((start, end, _, energy), label) in enumerate(zip(raw, labels)):
        start_bar = int(np.argmin(np.abs(grid - start)))
        bars = max(1, round((end - start) / bar_seconds))
        sections.append(
            Section(i, label, round(start, 3), round(end, 3),
                    start_bar, bars, round(min(energy, 1.0), 3))
        )
    return sections


def _label_sections(vectors: list[np.ndarray]) -> list[str]:
    """Regroupe les sections similaires sous une même lettre."""
    if not vectors:
        return []
    if len(vectors) == 1:
        return ["A"]

    matrix = np.vstack(vectors)
    n_clusters = int(np.clip(round(len(vectors) / 2), 2, min(6, len(vectors))))
    try:
        from sklearn.cluster import AgglomerativeClustering

        ids = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(matrix)
    except Exception:
        ids = np.arange(len(vectors))

    # On renomme dans l'ordre d'apparition, pour que la première section soit
    # toujours "A" et que le plan se lise de gauche à droite.
    order: dict[int, str] = {}
    labels: list[str] = []
    for cluster_id in ids:
        if cluster_id not in order:
            order[int(cluster_id)] = chr(ord("A") + len(order))
        labels.append(order[int(cluster_id)])
    return labels


def _zscore(matrix: np.ndarray) -> np.ndarray:
    mean = matrix.mean(axis=1, keepdims=True)
    std = matrix.std(axis=1, keepdims=True)
    return (matrix - mean) / np.maximum(std, 1e-6)
