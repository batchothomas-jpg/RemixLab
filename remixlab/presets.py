"""Presets de style.

Un preset rassemble tout ce qui définit un genre du point de vue de l'outil :

    - un tempo cible,
    - un groove (swing binaire ou ternaire),
    - une chaîne d'effets,
    - un plan d'arrangement typique,
    - un prompt texte, utilisé si tu passes par le remix génératif.

Les trois premiers s'appliquent instantanément sur CPU. Le prompt ne sert qu'au
module `remix`, quand tu veux que le modèle re-joue vraiment la matière.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .analyze import Analysis
from .audio_io import Audio
from . import fx
# Import explicite plutôt que `from . import rearrange` : le package réexporte
# une fonction du même nom que le module, qui masquerait celui-ci.
from .rearrange import (
    rearrange as _rearrange, retempo as _retempo, pitch_shift as _pitch_shift,
    swing as _swing, semitones_between as _semitones_between,
)


@dataclass
class Preset:
    name: str
    bpm: float                       # tempo cible
    swing: float = 0.0               # 0 = binaire, 0.5-0.7 = shuffle marqué
    chain: list[tuple[str, dict]] = field(default_factory=list)
    plan: str | None = None          # plan d'arrangement suggéré
    prompt: str = ""                 # pour le remix génératif
    note: str = ""                   # ce que le preset fait, en une phrase


# Les chaînes sont volontairement sobres : on cherche à colorer, pas à masquer
# l'instru d'origine. Tous les paramètres sont modifiables dans l'interface.
PRESETS: dict[str, Preset] = {
    "boom_bap": Preset(
        name="Boom bap",
        bpm=90, swing=0.55,
        chain=[
            ("bitcrush", {"bits": 11, "downsample": 2}),
            ("tilt", {"low_gain_db": 3.0, "high_gain_db": -4.5}),
            ("lowpass", {"cutoff_hz": 9000}),
            ("saturate", {"drive_db": 7.0, "mix": 0.8}),
            ("vinyl_noise", {"amount_db": -36}),
        ],
        plan="A A B A B A",
        prompt="90s boom bap hip hop instrumental, dusty sampled loop, "
               "swung drums, warm upright bass, vinyl crackle, MPC groove",
        note="Ralentit, swingue les croches, assombrit et sature comme un sampler 12 bits.",
    ),
    "lofi": Preset(
        name="Lo-fi / chill",
        bpm=78, swing=0.45,
        chain=[
            ("lowpass", {"cutoff_hz": 5200}),
            ("bitcrush", {"bits": 10, "downsample": 2}),
            ("wow_flutter", {"depth_ms": 3.5, "rate_hz": 0.5}),
            ("tilt", {"low_gain_db": 2.0, "high_gain_db": -3.0}),
            ("reverb", {"seconds": 1.8, "mix": 0.2, "damping": 0.55}),
            ("vinyl_noise", {"amount_db": -32}),
        ],
        plan="A B A B",
        prompt="lofi hip hop beat to study to, mellow rhodes chords, soft "
               "swung drums, tape saturation, warm and hazy, mono-ish",
        note="Tempo lent, bande passante étroite, pleurage de cassette et souffle de vinyle.",
    ),
    "trap": Preset(
        name="Trap",
        bpm=142, swing=0.0,
        chain=[
            ("highpass", {"cutoff_hz": 32}),
            ("tilt", {"low_gain_db": 4.5, "high_gain_db": 2.0}),
            ("saturate", {"drive_db": 4.0, "mix": 0.6}),
            ("stereo_width", {"width": 1.35}),
        ],
        plan="A A B A B B",
        prompt="modern trap instrumental, booming 808 bass, crisp rolling "
               "hi-hats, dark minor piano melody, wide and loud",
        note="Double le tempo ressenti, creuse les sub-graves et élargit la stéréo.",
    ),
    "drill": Preset(
        name="Drill (UK)",
        bpm=144, swing=0.0,
        chain=[
            ("highpass", {"cutoff_hz": 28}),
            ("tilt", {"low_gain_db": 5.0, "high_gain_db": 1.0}),
            ("saturate", {"drive_db": 5.0, "mix": 0.7}),
            ("reverb", {"seconds": 1.2, "mix": 0.14, "damping": 0.4}),
            ("stereo_width", {"width": 1.25}),
        ],
        plan="A B A B B",
        prompt="UK drill instrumental, sliding 808 bass, dark sinister strings, "
               "sparse menacing atmosphere, 140 bpm",
        note="Comme le trap mais plus sombre, avec une réverb courte sur l'ensemble.",
    ),
    "house": Preset(
        name="House",
        bpm=124, swing=0.15,
        chain=[
            ("highpass", {"cutoff_hz": 45}),
            ("sidechain", {"depth": 0.55, "beats_per_pump": 1.0}),
            ("tilt", {"low_gain_db": 2.0, "high_gain_db": 1.5}),
            ("saturate", {"drive_db": 4.0, "mix": 0.5}),
            ("stereo_width", {"width": 1.3}),
        ],
        plan="A x2 B x2 A B x2",
        prompt="classic house instrumental, four on the floor kick, warm analog "
               "chords, groovy bassline, club-ready, 124 bpm",
        note="Accélère, ajoute le pompage à la noire caractéristique du club.",
    ),
    "techno": Preset(
        name="Techno",
        bpm=132, swing=0.0,
        chain=[
            ("highpass", {"cutoff_hz": 40}),
            ("sidechain", {"depth": 0.7, "beats_per_pump": 1.0}),
            ("bitcrush", {"bits": 12, "downsample": 1}),
            ("saturate", {"drive_db": 8.0, "mix": 0.8}),
            ("reverb", {"seconds": 2.4, "mix": 0.18, "damping": 0.3}),
        ],
        plan="A x4 B x2 A x2",
        prompt="driving hypnotic techno, relentless kick, metallic percussion, "
               "dark modular textures, industrial, 132 bpm",
        note="Pompage marqué, saturation forte, longues boucles répétitives.",
    ),
    "dnb": Preset(
        name="Drum & bass",
        bpm=174, swing=0.0,
        chain=[
            ("highpass", {"cutoff_hz": 35}),
            ("tilt", {"low_gain_db": 3.5, "high_gain_db": 2.5}),
            ("saturate", {"drive_db": 6.0, "mix": 0.7}),
            ("stereo_width", {"width": 1.4}),
            ("reverb", {"seconds": 1.4, "mix": 0.12}),
        ],
        plan="A B A B B A",
        prompt="liquid drum and bass, fast breakbeat, deep rolling sub bass, "
               "lush atmospheric pads, 174 bpm",
        note="Passe au double tempo. Marche mieux en partant d'une instru autour de 87 BPM.",
    ),
    "afrobeats": Preset(
        name="Afrobeats",
        bpm=104, swing=0.3,
        chain=[
            ("tilt", {"low_gain_db": 2.5, "high_gain_db": 1.5}),
            ("saturate", {"drive_db": 3.5, "mix": 0.5}),
            ("stereo_width", {"width": 1.3}),
            ("reverb", {"seconds": 1.5, "mix": 0.16, "damping": 0.45}),
        ],
        plan="A B A B A",
        prompt="afrobeats instrumental, syncopated log drum groove, bright "
               "guitar licks, warm percussion, sunny and danceable",
        note="Groove légèrement swingué, mix ouvert et chaleureux.",
    ),
    "synthwave": Preset(
        name="Synthwave",
        bpm=100, swing=0.0,
        chain=[
            ("tilt", {"low_gain_db": 2.0, "high_gain_db": 2.5}),
            ("saturate", {"drive_db": 5.0, "mix": 0.6}),
            ("reverb", {"seconds": 3.0, "mix": 0.3, "damping": 0.25}),
            ("stereo_width", {"width": 1.5}),
        ],
        plan="A B A B B",
        prompt="80s synthwave instrumental, gated reverb drums, analog "
               "arpeggios, neon retro-futuristic mood, wide chorus pads",
        note="Grande réverb brillante et stéréo très large, esthétique 80s.",
    ),
    "cinematic": Preset(
        name="Cinématique / ambient",
        bpm=72, swing=0.0,
        chain=[
            ("lowpass", {"cutoff_hz": 11000}),
            ("reverb", {"seconds": 4.5, "mix": 0.42, "damping": 0.5,
                        "predelay_ms": 40}),
            ("tilt", {"low_gain_db": 1.5, "high_gain_db": -1.5}),
            ("stereo_width", {"width": 1.45}),
        ],
        plan="A B",
        prompt="cinematic ambient score, slow evolving strings, deep sub "
               "drones, spacious reverb, emotional and patient",
        note="Ralentit fortement et noie le tout dans une grande réverb.",
    ),
    "phonk": Preset(
        name="Phonk",
        bpm=136, swing=0.0,
        chain=[
            ("bitcrush", {"bits": 9, "downsample": 2}),
            ("tilt", {"low_gain_db": 5.5, "high_gain_db": -2.0}),
            ("saturate", {"drive_db": 10.0, "mix": 0.9}),
            ("lowpass", {"cutoff_hz": 8000}),
            ("vinyl_noise", {"amount_db": -38}),
        ],
        plan="A A B A",
        prompt="phonk beat, distorted cowbell melody, memphis rap sample, "
               "heavy 808s, gritty tape distortion, dark",
        note="Saturation extrême et graves énormes, texture volontairement sale.",
    ),
    "clean": Preset(
        name="Neutre (aucun effet)",
        bpm=0, swing=0.0, chain=[],
        prompt="",
        note="Ne change ni le tempo ni le son : utile pour ne faire que réarranger.",
    ),
}


def list_presets() -> list[str]:
    return list(PRESETS)


def get(name: str) -> Preset:
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in PRESETS:
        raise KeyError(
            f"Preset inconnu : « {name} ». Disponibles : {', '.join(PRESETS)}."
        )
    return PRESETS[key]


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

def apply_chain(audio: Audio, chain: list[tuple[str, dict]],
                bpm: float | None = None) -> Audio:
    """Déroule une chaîne d'effets décrite sous forme de données."""
    out = audio
    for fx_name, kwargs in chain:
        fn = getattr(fx, fx_name, None)
        if fn is None:
            raise KeyError(f"Effet inconnu : {fx_name}")
        params = dict(kwargs)
        if fx_name == "sidechain":
            params.setdefault("bpm", bpm or 120.0)
        out = fn(out, **params)
    return out


def apply_preset(audio: Audio, analysis: Analysis, preset: str | Preset,
                 do_retempo: bool = True, do_swing: bool = True,
                 do_fx: bool = True, use_plan: bool = False,
                 target_key: str | None = None) -> tuple[Audio, dict]:
    """Applique un preset complet et renvoie (audio, journal de ce qui a été fait).

    L'ordre importe : on réarrange d'abord (sur la grille d'origine, encore
    valable), puis on change le tempo, puis le groove, puis les effets — un
    filtre appliqué avant l'étirement temporel donnerait un résultat différent
    et moins prévisible.
    """
    p = get(preset) if isinstance(preset, str) else preset
    out = audio
    log: dict[str, str] = {"preset": p.name}

    grid = analysis
    if use_plan and p.plan:
        try:
            out = _rearrange(out, analysis, p.plan)
            log["plan"] = p.plan
            # Le morceau ne suit plus la chronologie d'origine : on redécoupe
            # la grille en concaténant celle de chaque bloc du plan.
            grid = _grid_for_plan(analysis, p.plan, out.duration)
        except ValueError as exc:
            log["plan"] = f"ignoré ({exc})"

    if target_key:
        semitones = _semitones_between(analysis.key, target_key)
        if semitones:
            out = _pitch_shift(out, semitones)
            log["transposition"] = f"{analysis.key} → {target_key} ({semitones:+d} demi-tons)"

    bpm_now = analysis.tempo
    if do_retempo and p.bpm > 0 and abs(p.bpm - analysis.tempo) > 0.5:
        try:
            out = _retempo(out, analysis.tempo, p.bpm)
            grid = grid.rescaled(p.bpm / analysis.tempo)
            bpm_now = p.bpm
            log["tempo"] = f"{analysis.tempo:.1f} → {p.bpm:.0f} BPM"
        except ValueError as exc:
            log["tempo"] = f"ignoré ({exc})"

    if do_swing and p.swing > 0:
        out = _swing(out, grid, p.swing)
        log["swing"] = f"{p.swing:.2f}"

    if do_fx and p.chain:
        out = apply_chain(out, p.chain, bpm=bpm_now)
        out = fx.limiter(out, ceiling_db=-0.8)
        log["effets"] = " → ".join(name for name, _ in p.chain)

    return out, log


def _grid_for_plan(analysis: Analysis, plan: str, duration: float) -> Analysis:
    """Reconstruit une grille de temps pour un morceau réarrangé.

    Le plan recolle des blocs pris à des endroits différents ; les positions de
    l'analyse d'origine ne veulent donc plus rien dire. Comme tous les blocs
    sont alignés sur la mesure et que le tempo n'a pas changé, il suffit de
    reposer une grille régulière sur la nouvelle durée.
    """
    beat = 60.0 / analysis.tempo
    beats = [i * beat for i in range(int(duration / beat) + 1)]
    return Analysis(
        path=analysis.path, sr=analysis.sr, duration=duration,
        tempo=analysis.tempo, key=analysis.key,
        key_confidence=analysis.key_confidence,
        beats=beats,
        downbeats=beats[:: analysis.beats_per_bar],
        beats_per_bar=analysis.beats_per_bar,
        sections=[],
    )
