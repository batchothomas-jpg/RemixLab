"""Remix génératif : faire re-jouer l'instrumentale dans un autre style.

Là où `fx` recolore le son existant, ce module le régénère : le modèle écoute
l'instru d'origine et en produit une nouvelle version qui suit sa structure
harmonique et rythmique mais adopte les instruments et le grain décrits par le
prompt. C'est l'équivalent de la fonction « remix » d'un service payant.

Le modèle est ACE-Step (Apache 2.0, gratuit, ~3,5 Go de poids téléchargés une
fois). Il expose trois tâches qui nous intéressent :

    audio2audio  — régénérer tout le morceau dans un autre style
    repaint      — régénérer uniquement une plage de temps
    extend       — prolonger le morceau avant ou après

Le point important pour une Radeon : ACE-Step ne connaît que CUDA, MPS et CPU.
DirectML n'est pas utilisable ici. Deux options, donc — CPU en local (lent mais
sans limite), ou le notebook Colab fourni (GPU gratuit, quelques secondes).
Le reste de RemixLab n'en dépend pas.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

from .audio_io import Audio, load, save

DEFAULT_CHECKPOINT = os.path.join(
    os.path.expanduser("~"), ".cache", "ace-step", "checkpoints"
)


@dataclass
class RemixSettings:
    """Réglages du modèle génératif.

    `strength` est le curseur principal : c'est la fidélité à l'original.
        0.75 — arrangement très proche, on ne change que la couleur
        0.55 — bon compromis : structure reconnaissable, instruments nouveaux
        0.35 — réinterprétation libre, seule l'ambiance générale subsiste

    `steps` règle le rapport qualité / temps de calcul. 27 suffit pour écouter,
    60 pour un rendu final.
    """

    prompt: str
    strength: float = 0.55
    steps: int = 27
    guidance: float = 15.0
    seed: int | None = None
    duration: float | None = None   # None = durée du fichier source
    lyrics: str = "[inst]"          # [inst] indique une piste instrumentale
    scheduler: str = "euler"


def is_available() -> bool:
    try:
        import acestep  # noqa: F401

        return True
    except ImportError:
        return False


def hardware_advice() -> str:
    """Ce que ce PC peut faire, et à quelle vitesse."""
    from .device import pick

    info = pick()
    if info.kind in ("cuda", "rocm"):
        return (f"{info.name} : le remix génératif tournera sur le GPU, "
                "comptez quelques secondes par minute d'audio.")
    if info.kind == "mps":
        return f"{info.name} : environ 30 s de calcul par minute d'audio."
    if info.kind == "directml":
        return (
            f"{info.name} détecté, mais ACE-Step ne sait pas utiliser DirectML.\n"
            "Le remix génératif se fera sur le CPU (comptez 5 à 15 minutes par "
            "minute d'audio), ou sur le GPU gratuit de Colab avec le notebook "
            "colab/remixlab_gpu.ipynb — quelques secondes.\n"
            "Le réarrangement, les effets et la séparation de stems, eux, "
            "utilisent bien ta Radeon ou restent instantanés sur CPU."
        )
    return (
        "Pas de GPU exploitable : le remix génératif tournera sur le CPU "
        "(5 à 15 minutes par minute d'audio). Pour un aller-retour rapide, "
        "utilise colab/remixlab_gpu.ipynb sur le GPU gratuit de Colab."
    )


_PIPELINE = None


def _get_pipeline(checkpoint_dir: str | None = None, cpu_offload: bool = True):
    """Charge le modèle une seule fois par session.

    Le premier appel télécharge les poids (~3,5 Go) dans le cache utilisateur ;
    les suivants sont immédiats.
    """
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    if not is_available():
        raise RuntimeError(
            "ACE-Step n'est pas installé. Dans le dossier du projet :\n"
            "  git clone https://github.com/ace-step/ACE-Step.git\n"
            "  pip install -e ./ACE-Step\n"
            "Ou lance install_remix.bat, qui fait les deux."
        )

    import torch
    from acestep.pipeline_ace_step import ACEStepPipeline

    on_gpu = torch.cuda.is_available()
    _PIPELINE = ACEStepPipeline(
        checkpoint_dir=checkpoint_dir or DEFAULT_CHECKPOINT,
        # bfloat16 accélère sur GPU ; sur CPU il est mal supporté et souvent
        # plus lent que float32, donc on ne le demande que si un GPU est là.
        dtype="bfloat16" if on_gpu else "float32",
        cpu_offload=cpu_offload and on_gpu,
        torch_compile=False,
    )
    return _PIPELINE


# ---------------------------------------------------------------------------
# Les trois opérations
# ---------------------------------------------------------------------------

def restyle(source: str | Audio, settings: RemixSettings,
            output_path: str | None = None,
            checkpoint_dir: str | None = None) -> str:
    """Régénère tout le morceau dans le style décrit par `settings.prompt`.

    Renvoie le chemin du fichier produit.

    >>> restyle("instru.wav", RemixSettings(
    ...     prompt="90s boom bap, dusty drums, upright bass", strength=0.6))
    """
    src_path, duration, cleanup = _as_file(source)
    try:
        pipeline = _get_pipeline(checkpoint_dir)
        out = output_path or _default_output(src_path, "restyle")
        results = pipeline(
            format="wav",
            audio_duration=settings.duration or duration,
            prompt=settings.prompt,
            lyrics=settings.lyrics,
            infer_step=settings.steps,
            guidance_scale=settings.guidance,
            scheduler_type=settings.scheduler,
            cfg_type="apg",
            omega_scale=10.0,
            manual_seeds=[settings.seed] if settings.seed is not None else None,
            audio2audio_enable=True,
            ref_audio_input=src_path,
            ref_audio_strength=float(min(max(settings.strength, 0.05), 0.95)),
            save_path=out,
        )
        return _first_audio(results, out)
    finally:
        cleanup()


def repaint(source: str | Audio, settings: RemixSettings,
            start: float, end: float, variance: float = 0.6,
            output_path: str | None = None,
            checkpoint_dir: str | None = None) -> str:
    """Régénère uniquement la plage [start, end] en secondes.

    Idéal pour refaire un pont qui ne fonctionne pas, ou pour varier le
    quatrième passage d'une boucle sans toucher au reste.
    """
    src_path, duration, cleanup = _as_file(source)
    try:
        pipeline = _get_pipeline(checkpoint_dir)
        out = output_path or _default_output(src_path, "repaint")
        results = pipeline(
            format="wav",
            task="repaint",
            audio_duration=settings.duration or duration,
            prompt=settings.prompt,
            lyrics=settings.lyrics,
            infer_step=settings.steps,
            guidance_scale=settings.guidance,
            scheduler_type=settings.scheduler,
            src_audio_path=src_path,
            repaint_start=int(start),
            repaint_end=int(end),
            retake_variance=float(min(max(variance, 0.0), 1.0)),
            manual_seeds=[settings.seed] if settings.seed is not None else None,
            save_path=out,
        )
        return _first_audio(results, out)
    finally:
        cleanup()


def extend(source: str | Audio, settings: RemixSettings,
           before: float = 0.0, after: float = 0.0,
           output_path: str | None = None,
           checkpoint_dir: str | None = None) -> str:
    """Prolonge le morceau : `before` secondes avant, `after` après.

    Le modèle compose une intro ou une outro cohérente avec l'existant — plus
    convaincant qu'une boucle rallongée quand il faut atteindre une durée
    précise.
    """
    src_path, duration, cleanup = _as_file(source)
    try:
        pipeline = _get_pipeline(checkpoint_dir)
        out = output_path or _default_output(src_path, "extend")
        results = pipeline(
            format="wav",
            task="extend",
            audio_duration=duration,
            prompt=settings.prompt,
            lyrics=settings.lyrics,
            infer_step=settings.steps,
            guidance_scale=settings.guidance,
            scheduler_type=settings.scheduler,
            src_audio_path=src_path,
            # Des bornes négatives ou au-delà de la durée déclenchent le mode
            # « extension » du modèle.
            repaint_start=int(-before),
            repaint_end=int(duration + after),
            manual_seeds=[settings.seed] if settings.seed is not None else None,
            save_path=out,
        )
        return _first_audio(results, out)
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def _as_file(source: str | Audio):
    """Le modèle veut un chemin ; on matérialise les buffers en fichier temporaire."""
    if isinstance(source, str):
        return source, load(source).duration, lambda: None

    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    handle.close()
    save(source, handle.name, normalize_peak=None)
    return handle.name, source.duration, lambda: os.unlink(handle.name)


def _default_output(src_path: str, suffix: str) -> str:
    base = os.path.splitext(os.path.basename(src_path))[0]
    os.makedirs("output", exist_ok=True)
    return os.path.join("output", f"{base}_{suffix}.wav")


def _first_audio(results, fallback: str) -> str:
    """Le pipeline renvoie les chemins produits suivis d'un JSON de paramètres."""
    if isinstance(results, (list, tuple)):
        for item in results:
            if isinstance(item, str) and item.lower().endswith(
                    (".wav", ".mp3", ".flac", ".ogg")):
                return item
    return fallback
