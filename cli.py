#!/usr/bin/env python3
"""RemixLab en ligne de commande.

    python cli.py info       instru.wav
    python cli.py style      instru.wav --preset boom_bap --plan
    python cli.py plan       instru.wav "A A B A" --bpm 90 --key "F min"
    python cli.py stems      instru.wav
    python cli.py generate   instru.wav --prompt "lofi jazz" --strength 0.55
    python cli.py hardware
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def _out_path(source: str, tag: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    base = os.path.splitext(os.path.basename(source))[0]
    os.makedirs("output", exist_ok=True)
    return os.path.join("output", f"{base}_{tag}.wav")


def cmd_info(args) -> int:
    from remixlab import analyze

    info = analyze(args.source, target_section_bars=args.section_bars)
    print(info.summary())
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            handle.write(info.to_json())
        print(f"\nAnalyse écrite dans {args.json}")
    return 0


def cmd_style(args) -> int:
    from remixlab import load, save, analyze, apply_preset
    from remixlab.presets import PRESETS

    if args.preset not in PRESETS:
        print(f"Preset inconnu. Disponibles : {', '.join(PRESETS)}", file=sys.stderr)
        return 2

    audio = load(args.source)
    info = analyze(audio)
    print(f"Source : {info.tempo:.1f} BPM · {info.key} · "
          f"{len(info.sections)} sections ({' '.join(s.label for s in info.sections)})")

    started = time.time()
    out, log = apply_preset(audio, info, args.preset, use_plan=args.plan,
                            target_key=args.key)
    path = save(out, _out_path(args.source, args.preset, args.output))

    for key, value in log.items():
        print(f"  {key:12s}: {value}")
    print(f"\n{path}  ({out.duration:.1f}s, calculé en {time.time()-started:.1f}s)")
    return 0


def cmd_plan(args) -> int:
    from remixlab import load, save, analyze, rearrange, retempo, transpose_to

    audio = load(args.source)
    info = analyze(audio)
    print(f"Sections détectées : {' '.join(s.label for s in info.sections)}")

    out = rearrange(audio, info, args.plan, crossfade=args.crossfade)
    if args.bpm:
        out = retempo(out, info.tempo, args.bpm)
    if args.key:
        out = transpose_to(out, info.key, args.key)

    path = save(out, _out_path(args.source, "plan", args.output))
    print(f"{path}  ({out.duration:.1f}s)")
    return 0


def cmd_stems(args) -> int:
    from remixlab import load
    from remixlab.separate import separate, STEM_FR

    audio = load(args.source)
    started = time.time()
    stems = separate(audio, model=args.model, device=args.device)

    directory = args.output or os.path.join(
        "output", os.path.splitext(os.path.basename(args.source))[0] + "_stems")
    os.makedirs(directory, exist_ok=True)
    paths = stems.save_all(directory)

    for name, path in paths.items():
        print(f"  {STEM_FR.get(name, name):10s} → {path}")
    print(f"\nTerminé en {time.time()-started:.1f}s")
    return 0


def cmd_generate(args) -> int:
    from remixlab.remix import RemixSettings, restyle, hardware_advice
    from remixlab.presets import PRESETS

    prompt = args.prompt
    if not prompt and args.preset:
        prompt = PRESETS[args.preset].prompt
    if not prompt:
        print("Il faut --prompt ou --preset.", file=sys.stderr)
        return 2

    print(hardware_advice())
    print(f"\nPrompt : {prompt}")

    settings = RemixSettings(prompt=prompt, strength=args.strength,
                             steps=args.steps, seed=args.seed)
    started = time.time()
    path = restyle(args.source, settings,
                   output_path=_out_path(args.source, "remix", args.output))
    print(f"{path}  (calculé en {time.time()-started:.0f}s)")
    return 0


def cmd_hardware(args) -> int:
    from remixlab.device import report
    from remixlab.separate import is_available as demucs_ok
    from remixlab.remix import is_available as ace_ok, hardware_advice

    print(report())
    print(f"\nDemucs (stems)     : {'installé' if demucs_ok() else 'absent'}")
    print(f"ACE-Step (remix)   : {'installé' if ace_ok() else 'absent'}")
    print(f"\n{hardware_advice()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="remixlab", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="analyser un morceau")
    p.add_argument("source")
    p.add_argument("--section-bars", type=int, default=8,
                   help="taille visée des sections, en mesures (défaut 8)")
    p.add_argument("--json", help="écrire l'analyse dans un fichier JSON")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("style", help="appliquer un preset de style")
    p.add_argument("source")
    p.add_argument("--preset", default="lofi")
    p.add_argument("--plan", action="store_true",
                   help="appliquer aussi le plan d'arrangement du preset")
    p.add_argument("--key", help="transposer vers cette tonalité, ex. \"F min\"")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_style)

    p = sub.add_parser("plan", help="réarranger selon un plan")
    p.add_argument("source")
    p.add_argument("plan", help='ex. "A A B A" ou "0-8 x2 16-24"')
    p.add_argument("--bpm", type=float)
    p.add_argument("--key")
    p.add_argument("--crossfade", type=float, default=0.02)
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("stems", help="séparer en batterie/basse/voix/harmonie")
    p.add_argument("source")
    p.add_argument("--model", default="htdemucs")
    p.add_argument("--device", default="auto",
                   choices=["auto", "gpu", "directml", "cpu"])
    p.add_argument("-o", "--output", help="dossier de sortie")
    p.set_defaults(func=cmd_stems)

    p = sub.add_parser("generate", help="remix génératif (ACE-Step)")
    p.add_argument("source")
    p.add_argument("--prompt")
    p.add_argument("--preset", help="utiliser le prompt d'un preset")
    p.add_argument("--strength", type=float, default=0.55,
                   help="fidélité à l'original, 0.05-0.95 (défaut 0.55)")
    p.add_argument("--steps", type=int, default=27)
    p.add_argument("--seed", type=int)
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("hardware", help="diagnostic du matériel et des modules")
    p.set_defaults(func=cmd_hardware)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except (RuntimeError, ValueError, KeyError) as exc:
        print(f"\nErreur : {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrompu.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
