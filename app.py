#!/usr/bin/env python3
"""Interface web locale de RemixLab.

    python app.py

Ouvre http://127.0.0.1:7860 dans le navigateur. Tout tourne sur ta machine :
aucun fichier ne sort, aucun compte, aucune limite d'usage.
"""
from __future__ import annotations

import os
import time

import gradio as gr

from remixlab import load, save, analyze, fx
from remixlab.audio_io import Audio
from remixlab.presets import PRESETS, apply_preset, apply_chain
from remixlab.rearrange import (
    rearrange, retempo, transpose_to, swing, semitones_between,
)

OUTPUT_DIR = "output"
KEYS = ["(inchangée)"] + [
    f"{note} {mode}"
    for note in ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    for mode in ["maj", "min"]
]


# ---------------------------------------------------------------------------
# Utilitaires partagés
# ---------------------------------------------------------------------------

# Gradio 6 a déplacé `theme` du constructeur Blocks vers launch(). On sert les
# deux générations, pour que le projet survive à une mise à jour de la lib.
_GRADIO_MAJOR = int(gr.__version__.split(".")[0])
_THEME = gr.themes.Soft()
_BLOCKS_KWARGS = {} if _GRADIO_MAJOR >= 6 else {"theme": _THEME}
_LAUNCH_KWARGS = {"theme": _THEME} if _GRADIO_MAJOR >= 6 else {}


def _stamped(tag: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return os.path.join(OUTPUT_DIR, f"{tag}_{time.strftime('%H%M%S')}.wav")


def _needs_source(state):
    if not state or not state.get("path"):
        raise gr.Error("Charge d'abord une instrumentale dans l'onglet « Analyse ».")
    return state


def _reload(state) -> tuple[Audio, object]:
    """Recharge l'audio source depuis le disque et récupère l'analyse en cache."""
    return load(state["path"]), state["analysis"]


# ---------------------------------------------------------------------------
# Onglet 1 — Analyse
# ---------------------------------------------------------------------------

def do_analyze(file_path, section_bars, state):
    if not file_path:
        raise gr.Error("Choisis un fichier audio.")

    audio = load(file_path)
    info = analyze(audio, target_section_bars=int(section_bars))
    state = {"path": file_path, "analysis": info}

    table = [
        [s.index, s.label, f"{s.start:.2f}", f"{s.end:.2f}",
         s.bars, f"{s.energy:.2f}"]
        for s in info.sections
    ]
    plan = " ".join(s.label for s in info.sections)
    headline = (
        f"### {os.path.basename(file_path)}\n"
        f"**{info.tempo:.1f} BPM** · tonalité **{info.key}** "
        f"(confiance {info.key_confidence:.0%}) · durée {info.duration:.1f}s · "
        f"{len(info.downbeats)} mesures\n\n"
        f"Structure détectée : `{plan}`\n\n"
        f"Copie ce plan dans l'onglet « Réarranger » et modifie-le : "
        f"`A A B A` pour une structure pop, `B x4` pour boucler le refrain."
    )
    return headline, table, plan, state


# ---------------------------------------------------------------------------
# Onglet 2 — Style
# ---------------------------------------------------------------------------

def do_style(preset_key, use_plan, do_tempo, do_swing, do_fx, key_choice, state):
    state = _needs_source(state)
    audio, info = _reload(state)

    target_key = None if key_choice == KEYS[0] else key_choice
    out, log = apply_preset(audio, info, preset_key, do_retempo=do_tempo,
                            do_swing=do_swing, do_fx=do_fx,
                            use_plan=use_plan, target_key=target_key)
    path = save(out, _stamped(preset_key))

    lines = [f"**{PRESETS[preset_key].name}** — {PRESETS[preset_key].note}", ""]
    lines += [f"- {k} : {v}" for k, v in log.items() if k != "preset"]
    lines.append(f"- durée : {out.duration:.1f}s")
    return path, "\n".join(lines)


def preset_description(preset_key):
    p = PRESETS[preset_key]
    bits = [f"**{p.name}** — {p.note}"]
    if p.bpm:
        bits.append(f"Tempo cible : {p.bpm:.0f} BPM")
    if p.swing:
        bits.append(f"Swing : {p.swing:.2f}")
    if p.plan:
        bits.append(f"Plan suggéré : `{p.plan}`")
    if p.prompt:
        bits.append(f"Prompt IA : _{p.prompt}_")
    return "  \n".join(bits)


# ---------------------------------------------------------------------------
# Onglet 3 — Réarranger
# ---------------------------------------------------------------------------

def do_rearrange(plan, bpm, key_choice, swing_amount, crossfade, state):
    state = _needs_source(state)
    audio, info = _reload(state)

    out = rearrange(audio, info, plan, crossfade=float(crossfade))
    notes = [f"Plan appliqué : `{plan}`"]
    grid = info

    if bpm and abs(float(bpm) - info.tempo) > 0.5:
        ratio = float(bpm) / info.tempo
        out = retempo(out, info.tempo, float(bpm))
        grid = grid.rescaled(ratio)
        notes.append(f"Tempo : {info.tempo:.1f} → {float(bpm):.0f} BPM")

    if key_choice != KEYS[0]:
        semis = semitones_between(info.key, key_choice)
        out = transpose_to(out, info.key, key_choice)
        notes.append(f"Transposition : {info.key} → {key_choice} ({semis:+d} demi-tons)")

    if swing_amount > 0.01:
        out = swing(out, grid, float(swing_amount))
        notes.append(f"Swing : {swing_amount:.2f}")

    path = save(out, _stamped("plan"))
    notes.append(f"Durée : {out.duration:.1f}s")
    return path, "  \n".join(notes)


# ---------------------------------------------------------------------------
# Onglet 4 — Effets à la main
# ---------------------------------------------------------------------------

def do_fx(lp, hp, low_db, high_db, drive, bits, downsample, wow,
          pump_depth, pump_beats, rev_time, rev_mix, width, noise, state):
    state = _needs_source(state)
    audio, info = _reload(state)

    chain: list[tuple[str, dict]] = []
    if hp > 20:
        chain.append(("highpass", {"cutoff_hz": hp}))
    if lp < 20000:
        chain.append(("lowpass", {"cutoff_hz": lp}))
    if abs(low_db) > 0.1 or abs(high_db) > 0.1:
        chain.append(("tilt", {"low_gain_db": low_db, "high_gain_db": high_db}))
    if bits < 16 or downsample > 1:
        chain.append(("bitcrush", {"bits": int(bits), "downsample": int(downsample)}))
    if drive > 0.1:
        chain.append(("saturate", {"drive_db": drive}))
    if wow > 0.05:
        chain.append(("wow_flutter", {"depth_ms": wow}))
    if pump_depth > 0.01:
        chain.append(("sidechain", {"depth": pump_depth,
                                    "beats_per_pump": pump_beats}))
    if rev_mix > 0.01:
        chain.append(("reverb", {"seconds": rev_time, "mix": rev_mix}))
    if abs(width - 1.0) > 0.01:
        chain.append(("stereo_width", {"width": width}))
    if noise > -79:
        chain.append(("vinyl_noise", {"amount_db": noise}))

    if not chain:
        raise gr.Error("Aucun effet actif : bouge au moins un curseur.")

    out = apply_chain(audio, chain, bpm=info.tempo)
    out = fx.limiter(out, ceiling_db=-0.8)
    path = save(out, _stamped("fx"))
    recipe = "\n".join(f"- `{name}` {kwargs}" for name, kwargs in chain)
    return path, f"Chaîne appliquée :\n{recipe}"


# ---------------------------------------------------------------------------
# Onglet 5 — Stems
# ---------------------------------------------------------------------------

_STEM_CACHE: dict[str, object] = {}


def do_separate(model, device, state):
    state = _needs_source(state)
    from remixlab.separate import separate, is_available

    if not is_available():
        raise gr.Error("Demucs n'est pas installé. Lance install_stems.bat "
                       "ou : pip install demucs")

    audio, _ = _reload(state)
    started = time.time()
    stems = separate(audio, model=model, device=device, progress=False)
    _STEM_CACHE[state["path"]] = stems

    directory = os.path.join(OUTPUT_DIR, "stems")
    os.makedirs(directory, exist_ok=True)
    paths = stems.save_all(directory)
    elapsed = time.time() - started

    return (paths["drums"], paths["bass"], paths["other"], paths["vocals"],
            f"Séparation terminée en {elapsed:.0f}s avec `{model}`. "
            f"Les quatre fichiers sont dans `output/stems/`.")


def do_stem_mix(g_drums, g_bass, g_other, g_vocals, state):
    state = _needs_source(state)
    stems = _STEM_CACHE.get(state["path"])
    if stems is None:
        raise gr.Error("Sépare d'abord le morceau avec le bouton au-dessus.")

    out = stems.remix({"drums": g_drums, "bass": g_bass,
                       "other": g_other, "vocals": g_vocals})
    out = fx.limiter(out, ceiling_db=-0.8)
    path = save(out, _stamped("stemmix"))
    return path, (f"Mix : batterie {g_drums:+.0f} dB · basse {g_bass:+.0f} dB · "
                  f"harmonie {g_other:+.0f} dB · voix {g_vocals:+.0f} dB")


# ---------------------------------------------------------------------------
# Onglet 6 — Remix génératif
# ---------------------------------------------------------------------------

def do_generate(prompt, strength, steps, seed, state):
    state = _needs_source(state)
    from remixlab.remix import RemixSettings, restyle, is_available

    if not is_available():
        raise gr.Error(
            "ACE-Step n'est pas installé. Lance install_remix.bat, ou utilise "
            "le notebook colab/remixlab_gpu.ipynb sur le GPU gratuit de Colab."
        )
    if not prompt.strip():
        raise gr.Error("Décris le style visé dans le prompt.")

    settings = RemixSettings(
        prompt=prompt.strip(), strength=float(strength), steps=int(steps),
        seed=int(seed) if seed and int(seed) >= 0 else None,
    )
    started = time.time()
    path = restyle(state["path"], settings, output_path=_stamped("remix"))
    return path, f"Généré en {time.time()-started:.0f}s · fidélité {strength:.2f}"


def use_preset_prompt(preset_key):
    return PRESETS[preset_key].prompt


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

def build() -> gr.Blocks:
    from remixlab.device import report
    from remixlab.remix import hardware_advice

    preset_keys = list(PRESETS)

    with gr.Blocks(title="RemixLab", **_BLOCKS_KWARGS) as demo:
        state = gr.State({})

        gr.Markdown(
            "# RemixLab\n"
            "Importe une instrumentale, analyse-la, puis réarrange-la, "
            "change son style, sépare ses stems ou fais-la re-jouer par un "
            "modèle. Tout tourne en local."
        )

        # --- Analyse ------------------------------------------------------
        with gr.Tab("1 · Analyse"):
            with gr.Row():
                with gr.Column(scale=2):
                    source = gr.Audio(label="Instrumentale", type="filepath")
                    section_bars = gr.Slider(
                        2, 32, value=8, step=2,
                        label="Taille visée des sections (mesures)",
                        info="8 découpe en couplets ; 4 découpe plus fin.")
                    analyze_btn = gr.Button("Analyser", variant="primary")
                with gr.Column(scale=3):
                    summary = gr.Markdown()
            sections_table = gr.Dataframe(
                headers=["#", "Section", "Début (s)", "Fin (s)", "Mesures", "Énergie"],
                label="Sections détectées", interactive=False)
            detected_plan = gr.Textbox(label="Plan détecté", interactive=False)

        # --- Style --------------------------------------------------------
        with gr.Tab("2 · Style"):
            gr.Markdown(
                "Un preset change le tempo, le groove et la couleur du son "
                "d'un coup. Instantané, sans GPU."
            )
            with gr.Row():
                with gr.Column():
                    preset = gr.Dropdown(preset_keys, value="boom_bap",
                                         label="Style")
                    preset_info = gr.Markdown(preset_description("boom_bap"))
                    with gr.Row():
                        opt_plan = gr.Checkbox(False, label="Appliquer aussi le plan")
                        opt_tempo = gr.Checkbox(True, label="Changer le tempo")
                    with gr.Row():
                        opt_swing = gr.Checkbox(True, label="Appliquer le swing")
                        opt_fx = gr.Checkbox(True, label="Appliquer les effets")
                    style_key = gr.Dropdown(KEYS, value=KEYS[0],
                                            label="Transposer vers")
                    style_btn = gr.Button("Rendre", variant="primary")
                with gr.Column():
                    style_out = gr.Audio(label="Résultat", type="filepath")
                    style_log = gr.Markdown()

        # --- Réarranger ---------------------------------------------------
        with gr.Tab("3 · Réarranger"):
            gr.Markdown(
                "Écris la structure voulue avec les lettres de l'onglet 1.\n\n"
                "`A A B A` structure pop · `B x4` boucle le refrain · "
                "`0-8 x2 16-24` plages de mesures explicites."
            )
            with gr.Row():
                with gr.Column():
                    plan_box = gr.Textbox(label="Plan", value="A B A B",
                                          placeholder="A A B A")
                    plan_bpm = gr.Number(label="Tempo cible (0 = inchangé)", value=0)
                    plan_key = gr.Dropdown(KEYS, value=KEYS[0],
                                           label="Transposer vers")
                    plan_swing = gr.Slider(0, 1, value=0, step=0.05, label="Swing")
                    plan_xfade = gr.Slider(
                        0, 0.2, value=0.02, step=0.005,
                        label="Crossfade aux coupes (s)",
                        info="20 ms suffisent à supprimer les clics.")
                    plan_btn = gr.Button("Rendre", variant="primary")
                with gr.Column():
                    plan_out = gr.Audio(label="Résultat", type="filepath")
                    plan_log = gr.Markdown()

        # --- Effets -------------------------------------------------------
        with gr.Tab("4 · Effets"):
            gr.Markdown("Chaîne manuelle, appliquée dans l'ordre affiché.")
            with gr.Row():
                with gr.Column():
                    f_hp = gr.Slider(20, 400, value=20, step=5,
                                     label="Passe-haut (Hz)")
                    f_lp = gr.Slider(500, 20000, value=20000, step=100,
                                     label="Passe-bas (Hz)")
                    f_low = gr.Slider(-12, 12, value=0, step=0.5,
                                      label="Graves (dB)")
                    f_high = gr.Slider(-12, 12, value=0, step=0.5,
                                       label="Aigus (dB)")
                    f_drive = gr.Slider(0, 18, value=0, step=0.5,
                                        label="Saturation (dB)")
                with gr.Column():
                    f_bits = gr.Slider(6, 16, value=16, step=1,
                                       label="Résolution (bits)")
                    f_ds = gr.Slider(1, 8, value=1, step=1,
                                     label="Décimation (÷ fréquence)")
                    f_wow = gr.Slider(0, 8, value=0, step=0.1,
                                      label="Pleurage cassette (ms)")
                    f_pump = gr.Slider(0, 0.95, value=0, step=0.05,
                                       label="Pompage sidechain")
                    f_pumpb = gr.Slider(0.25, 4, value=1, step=0.25,
                                        label="Pompage : temps par cycle")
                with gr.Column():
                    f_revt = gr.Slider(0.2, 6, value=1.6, step=0.1,
                                       label="Réverbération (s)")
                    f_revm = gr.Slider(0, 0.8, value=0, step=0.02,
                                       label="Réverbération (dosage)")
                    f_width = gr.Slider(0, 2, value=1, step=0.05,
                                        label="Largeur stéréo")
                    f_noise = gr.Slider(-80, -20, value=-80, step=1,
                                        label="Souffle vinyle (dB)")
                    fx_btn = gr.Button("Rendre", variant="primary")
            fx_out = gr.Audio(label="Résultat", type="filepath")
            fx_log = gr.Markdown()

        # --- Stems --------------------------------------------------------
        with gr.Tab("5 · Stems"):
            gr.Markdown(
                "Sépare la batterie, la basse, la voix et le reste, puis "
                "redose-les. Compter environ une minute de calcul par minute "
                "d'audio sur CPU."
            )
            with gr.Row():
                stem_model = gr.Dropdown(
                    ["htdemucs", "htdemucs_ft", "htdemucs_6s"],
                    value="htdemucs", label="Modèle")
                stem_device = gr.Dropdown(
                    ["auto", "gpu", "directml", "cpu"], value="auto",
                    label="Calcul")
                sep_btn = gr.Button("Séparer", variant="primary")
            with gr.Row():
                out_drums = gr.Audio(label="Batterie", type="filepath")
                out_bass = gr.Audio(label="Basse", type="filepath")
            with gr.Row():
                out_other = gr.Audio(label="Harmonie", type="filepath")
                out_vocals = gr.Audio(label="Voix", type="filepath")
            sep_log = gr.Markdown()

            gr.Markdown("### Redoser les stems  \n"
                        "Descends un curseur à -60 dB pour couper le stem.")
            with gr.Row():
                g_drums = gr.Slider(-60, 12, value=0, step=1, label="Batterie (dB)")
                g_bass = gr.Slider(-60, 12, value=0, step=1, label="Basse (dB)")
                g_other = gr.Slider(-60, 12, value=0, step=1, label="Harmonie (dB)")
                g_vocals = gr.Slider(-60, 12, value=0, step=1, label="Voix (dB)")
            mix_btn = gr.Button("Mixer", variant="primary")
            mix_out = gr.Audio(label="Mix", type="filepath")
            mix_log = gr.Markdown()

        # --- Remix IA -----------------------------------------------------
        with gr.Tab("6 · Remix IA"):
            gr.Markdown(
                "Le modèle réécoute l'instru et la re-joue dans le style "
                "décrit. C'est la seule fonction qui demande vraiment de la "
                "puissance de calcul.\n\n" + hardware_advice()
            )
            with gr.Row():
                with gr.Column():
                    gen_prompt = gr.Textbox(
                        label="Style visé (en anglais, le modèle le comprend mieux)",
                        lines=3,
                        value=PRESETS["boom_bap"].prompt)
                    gen_from_preset = gr.Dropdown(
                        preset_keys, value="boom_bap",
                        label="Reprendre le prompt d'un preset")
                    gen_strength = gr.Slider(
                        0.05, 0.95, value=0.55, step=0.05,
                        label="Fidélité à l'original",
                        info="0.75 = on ne change que la couleur · "
                             "0.35 = réinterprétation libre")
                    gen_steps = gr.Slider(10, 100, value=27, step=1,
                                          label="Étapes de diffusion",
                                          info="27 pour écouter, 60 pour un rendu final")
                    gen_seed = gr.Number(label="Graine (-1 = aléatoire)", value=-1)
                    gen_btn = gr.Button("Générer", variant="primary")
                with gr.Column():
                    gen_out = gr.Audio(label="Résultat", type="filepath")
                    gen_log = gr.Markdown()

        with gr.Accordion("Matériel détecté", open=False):
            gr.Markdown(f"```\n{report()}\n```")

        # --- Câblage ------------------------------------------------------
        analyze_btn.click(do_analyze, [source, section_bars, state],
                          [summary, sections_table, detected_plan, state])
        detected_plan.change(lambda p: p or "A B A B", detected_plan, plan_box)

        preset.change(preset_description, preset, preset_info)
        style_btn.click(do_style,
                        [preset, opt_plan, opt_tempo, opt_swing, opt_fx,
                         style_key, state],
                        [style_out, style_log])

        plan_btn.click(do_rearrange,
                       [plan_box, plan_bpm, plan_key, plan_swing, plan_xfade, state],
                       [plan_out, plan_log])

        fx_btn.click(do_fx,
                     [f_lp, f_hp, f_low, f_high, f_drive, f_bits, f_ds, f_wow,
                      f_pump, f_pumpb, f_revt, f_revm, f_width, f_noise, state],
                     [fx_out, fx_log])

        sep_btn.click(do_separate, [stem_model, stem_device, state],
                      [out_drums, out_bass, out_other, out_vocals, sep_log])
        mix_btn.click(do_stem_mix, [g_drums, g_bass, g_other, g_vocals, state],
                      [mix_out, mix_log])

        gen_from_preset.change(use_preset_prompt, gen_from_preset, gen_prompt)
        gen_btn.click(do_generate,
                      [gen_prompt, gen_strength, gen_steps, gen_seed, state],
                      [gen_out, gen_log])

    return demo


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    build().launch(server_name="127.0.0.1", server_port=7860,
                   inbrowser=True, show_api=False, **_LAUNCH_KWARGS)
