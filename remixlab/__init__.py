"""RemixLab — un atelier de remix local, gratuit et hors ligne.

Trois couches, indépendantes les unes des autres :

    analyze    lit le morceau : tempo, mesures, tonalité, sections
    rearrange  découpe et recompose sur la grille de mesures
    fx         recolore le son (filtres, saturation, pompage, réverbération)

    separate   isole batterie / basse / voix / harmonie (Demucs)
    remix      régénère la musique dans un autre style (ACE-Step)

Les trois premières sont instantanées sur CPU et n'ont aucune dépendance
lourde. Les deux dernières sont optionnelles et se chargent à la demande.

Exemple minimal :

    from remixlab import analyze, load, save, apply_preset

    audio = load("mon_instru.wav")
    info = analyze(audio)
    print(info.summary())

    out, log = apply_preset(audio, info, "boom_bap", use_plan=True)
    save(out, "mon_instru_boombap.wav")
"""

from .audio_io import Audio, load, save, concat, mix, fade  # noqa: F401
from .analyze import Analysis, Section, analyze  # noqa: F401
from .rearrange import (  # noqa: F401
    rearrange, parse_plan, slice_bars, take, loop_section, extend_to,
    time_stretch, pitch_shift, retempo, transpose_to, swing, semitones_between,
)
from .presets import (  # noqa: F401
    Preset, PRESETS, apply_preset, apply_chain, list_presets, get as get_preset,
)
from . import fx  # noqa: F401

__version__ = "1.0.0"

__all__ = [
    "Audio", "load", "save", "concat", "mix", "fade",
    "Analysis", "Section", "analyze",
    "rearrange", "parse_plan", "slice_bars", "take", "loop_section",
    "extend_to", "time_stretch", "pitch_shift", "retempo", "transpose_to",
    "swing", "semitones_between",
    "Preset", "PRESETS", "apply_preset", "apply_chain", "list_presets",
    "get_preset", "fx",
]
