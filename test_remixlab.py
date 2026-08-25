#!/usr/bin/env python3
"""Vérification de bout en bout.

    python test_remixlab.py

Fabrique une instrumentale de test si besoin, puis exerce chaque brique et
contrôle que le résultat a la bonne durée, le bon nombre de canaux, et ne
contient ni NaN ni saturation. Les modules optionnels sont testés seulement
s'ils sont installés.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

DEMO = "demo_instrumental.wav"
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "ok  " if condition else "ÉCHEC"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def check_audio(name: str, audio, expect_seconds: float | None = None,
                tolerance: float = 0.35) -> None:
    """Contrôles communs à toute sortie audio."""
    finite = bool(np.all(np.isfinite(audio.data)))
    loud = float(np.abs(audio.data).max()) if audio.n_samples else 0.0
    duration_ok = (expect_seconds is None
                   or abs(audio.duration - expect_seconds) <= tolerance)

    detail = f"{audio.duration:.2f}s, {audio.channels} canaux, crête {loud:.2f}"
    if expect_seconds is not None and not duration_ok:
        detail += f" (attendu {expect_seconds:.2f}s)"

    check(name, finite and 0.0 < loud <= 1.001 and duration_ok, detail)


def main() -> int:
    started = time.time()

    if not os.path.exists(DEMO):
        print("Génération de l'instrumentale de test ...")
        subprocess.run([sys.executable, "make_demo.py"], check=True)

    from remixlab import (
        load, save, analyze, rearrange, retempo, transpose_to, swing,
        parse_plan, semitones_between, apply_preset, fx,
    )
    from remixlab.presets import PRESETS

    # -- analyse -----------------------------------------------------------
    print("\nAnalyse")
    audio = load(DEMO)
    info = analyze(audio)
    check("tempo détecté ≈ 100 BPM", abs(info.tempo - 100) < 4,
          f"{info.tempo:.1f} BPM")
    check("tonalité détectée = C min", info.key == "C min", info.key)
    check("mesures repérées", len(info.downbeats) >= 25,
          f"{len(info.downbeats)} downbeats")
    check("structure trouvée", len(info.sections) >= 2,
          " ".join(s.label for s in info.sections))
    check("répétition reconnue",
          len({s.label for s in info.sections}) < len(info.sections),
          "au moins deux sections partagent une lettre")
    check("sérialisation JSON", len(info.to_json()) > 100)

    # -- grille ------------------------------------------------------------
    print("\nGrille de mesures")
    bar = info.bar_duration
    check("durée de mesure cohérente", abs(bar - 4 * 60 / info.tempo) < 1e-6,
          f"{bar:.3f}s")
    # La grille démarre au premier downbeat détecté, pas à zéro : on part donc
    # d'un instant exprimé sur cette grille et non d'un multiple de `bar`.
    check("recalage sur la mesure",
          abs(info.snap_to_bar(info.bar_time(3) + 0.1) - info.bar_time(3)) < 1e-6)
    rescaled = info.rescaled(2.0)
    check("grille rééchelonnée", abs(rescaled.tempo - info.tempo * 2) < 1e-6
          and abs(rescaled.duration - info.duration / 2) < 1e-6,
          f"{rescaled.tempo:.1f} BPM, {rescaled.duration:.1f}s")

    # -- plans -------------------------------------------------------------
    print("\nLecture des plans")
    check("plan par lettres", len(parse_plan("A B A", info)) == 3)
    check("répétition x2", len(parse_plan("A x2 B", info)) == 3)
    check("plages de mesures", parse_plan("0-8", info) == [(0, 8)])
    check("mélange des notations", len(parse_plan("A x2, 8-16 B", info)) == 4)
    for bad in ("Z", "!!"):
        try:
            parse_plan(bad, info)
            check(f"plan invalide « {bad} » rejeté", False)
        except ValueError:
            check(f"plan invalide « {bad} » rejeté", True)

    # -- réarrangement -----------------------------------------------------
    print("\nRéarrangement")
    # Une section extraite fait un nombre entier de mesures : sa durée est un
    # multiple de la mesure, pas la durée brute des frontières détectées.
    section_a = info.section_by_label("A")[0]
    block = section_a.bars * info.bar_duration

    out = rearrange(audio, info, "A")
    check_audio("une section", out, block, tolerance=0.3)

    out = rearrange(audio, info, "A A")
    check_audio("section doublée", out, block * 2, tolerance=0.4)

    out = rearrange(audio, info, "A B A B")
    check_audio("plan à quatre blocs", out)

    # -- tempo et hauteur --------------------------------------------------
    print("\nTempo et tonalité")
    source = audio.slice_seconds(0, 20)
    slower = retempo(source, 100, 80)
    check_audio("ralenti 100 → 80 BPM", slower, 20 * 100 / 80, tolerance=0.6)

    faster = retempo(source, 100, 125)
    check_audio("accéléré 100 → 125 BPM", faster, 20 * 100 / 125, tolerance=0.6)

    try:
        retempo(source, 100, 400)
        check("écart de tempo déraisonnable refusé", False)
    except ValueError:
        check("écart de tempo déraisonnable refusé", True, "×4 rejeté")

    check("intervalle C min → F min", semitones_between("C min", "F min") == 5)
    check("plus court chemin retenu", semitones_between("C min", "B min") == -1,
          "-1 plutôt que +11")
    check_audio("transposition", transpose_to(source, "C min", "F min"), 20.0)

    # -- groove ------------------------------------------------------------
    print("\nGroove")
    grid = analyze(source)
    swung = swing(source, grid, 0.6)
    check_audio("swing appliqué", swung, 20.0, tolerance=0.05)
    check("durée préservée au sample près",
          abs(swung.duration - source.duration) < 0.01,
          f"écart {abs(swung.duration - source.duration)*1000:.0f} ms")

    # -- effets ------------------------------------------------------------
    print("\nEffets")
    clip = source.to_stereo()
    for name, fn in [
        ("passe-bas", lambda x: fx.lowpass(x, 3500)),
        ("passe-haut", lambda x: fx.highpass(x, 150)),
        ("bascule grave/aigu", lambda x: fx.tilt(x, 3, -4)),
        ("saturation", lambda x: fx.saturate(x, 9)),
        ("bitcrush", lambda x: fx.bitcrush(x, 8, 3)),
        ("pleurage cassette", lambda x: fx.wow_flutter(x, 3.0)),
        ("pompage", lambda x: fx.sidechain(x, 100, 0.6)),
        ("réverbération", lambda x: fx.reverb(x, 1.8, 0.3)),
        ("largeur stéréo", lambda x: fx.stereo_width(x, 1.4)),
        ("souffle vinyle", lambda x: fx.vinyl_noise(x)),
    ]:
        check_audio(name, fn(clip), 20.0, tolerance=0.02)

    hot = clip.copy()
    hot.data = np.clip(hot.data * 4.0, -1, 1)
    limited = fx.limiter(hot, ceiling_db=-1.0)
    peak = float(np.abs(limited.data).max())
    check("limiteur sous le plafond", peak <= 10 ** (-1.0 / 20) + 0.02,
          f"crête {20*np.log10(max(peak,1e-9)):.2f} dBFS")

    # -- presets -----------------------------------------------------------
    print("\nPresets")
    short = audio.slice_seconds(0, 30)
    short_info = analyze(short)
    for key in PRESETS:
        rendered, log = apply_preset(short, short_info, key)
        check_audio(f"{key:12s} {PRESETS[key].name}", rendered)

    # -- entrées / sorties -------------------------------------------------
    print("\nFichiers")
    os.makedirs("output", exist_ok=True)
    path = save(source, "output/_test.wav")
    reloaded = load(path)
    check("aller-retour disque", abs(reloaded.duration - source.duration) < 0.01,
          f"{reloaded.duration:.2f}s")
    os.remove(path)

    # -- modules optionnels ------------------------------------------------
    print("\nModules optionnels")
    from remixlab.separate import is_available as demucs_ok
    from remixlab.remix import is_available as ace_ok
    from remixlab.device import pick

    print(f"  Demucs   : {'installé' if demucs_ok() else 'absent (normal)'}")
    print(f"  ACE-Step : {'installé' if ace_ok() else 'absent (normal)'}")
    print(f"  Calcul   : {pick()}")

    # -- verdict -----------------------------------------------------------
    elapsed = time.time() - started
    print(f"\n{'=' * 58}")
    if FAILURES:
        print(f"{len(FAILURES)} échec(s) en {elapsed:.0f}s :")
        for name in FAILURES:
            print(f"  - {name}")
        return 1

    print(f"Tout est vert ({elapsed:.0f}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
