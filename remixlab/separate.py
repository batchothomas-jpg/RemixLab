"""Séparation en stems avec Demucs.

Demucs (Meta, licence MIT) est le meilleur séparateur ouvert. Il découpe une
piste en 4 stems : batterie, basse, voix, et « autres » (le reste harmonique).

Deux usages ici :
    - remixer à la main en changeant l'équilibre entre les stems,
    - régénérer un seul stem avec le module `remix` en gardant les autres.

Sur Radeon, Demucs tourne sous DirectML ou sur CPU. Compter environ une minute
de calcul par minute d'audio sur un CPU récent — largement supportable pour un
usage ponctuel.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import numpy as np

from .audio_io import Audio, load, save, mix
from .device import pick

STEM_NAMES = ("drums", "bass", "other", "vocals")
STEM_FR = {"drums": "batterie", "bass": "basse",
           "other": "harmonie", "vocals": "voix"}


@dataclass
class Stems:
    """Les quatre stems d'un morceau, plus quelques recompositions utiles."""

    drums: Audio
    bass: Audio
    other: Audio
    vocals: Audio
    model: str = "htdemucs"

    def __getitem__(self, name: str) -> Audio:
        return getattr(self, name)

    def as_dict(self) -> dict[str, Audio]:
        return {n: getattr(self, n) for n in STEM_NAMES}

    def instrumental(self) -> Audio:
        """Tout sauf la voix."""
        return mix([self.drums, self.bass, self.other])

    def acapella(self) -> Audio:
        return self.vocals

    def rhythm(self) -> Audio:
        """Batterie + basse : le squelette rythmique."""
        return mix([self.drums, self.bass])

    def remix(self, gains_db: dict[str, float]) -> Audio:
        """Recompose en dosant chaque stem.

        >>> stems.remix({"drums": 0, "bass": +3, "other": -6, "vocals": -60})
        """
        layers, gains = [], []
        for name in STEM_NAMES:
            gain = gains_db.get(name, 0.0)
            if gain > -59:  # -60 dB = stem coupé
                layers.append(getattr(self, name))
                gains.append(gain)
        return mix(layers, gains)

    def save_all(self, directory: str, prefix: str = "",
                 extension: str = ".wav") -> dict[str, str]:
        paths = {}
        for name, audio in self.as_dict().items():
            path = os.path.join(directory, f"{prefix}{name}{extension}")
            paths[name] = save(audio, path, normalize_peak=None)
        return paths


def is_available() -> bool:
    try:
        import demucs  # noqa: F401

        return True
    except ImportError:
        return False


_MODEL_CACHE: dict[str, object] = {}


class _WorkerCrashed(RuntimeError):
    """Le sous-processus de calcul isolé s'est arrêté anormalement."""


def _apply_model_isolated(model: str, tensor, device_kind: str,
                          shifts: int, overlap: float):
    """Lance apply_model() dans un sous-processus et récupère son résultat.

    DirectML signale un opérateur manquant (ex. ComplexFloat, utilisé par la
    FFT interne de htdemucs) par un log fatal qui appelle abort() côté C++ :
    ça tue le process net, sans exception Python à intercepter. En isolant
    l'essai dans un sous-processus, un crash de ce genre ne fait tomber que
    lui — le process appelant reste sain et peut retenter sur CPU.
    """
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "in.npy")
        out_path = os.path.join(tmp, "out.npy")
        np.save(in_path, tensor.numpy())

        result = subprocess.run([
            sys.executable, "-m", "remixlab.separate", "--worker",
            in_path, out_path, model, device_kind, str(shifts), str(overlap),
        ])

        if result.returncode != 0 or not os.path.exists(out_path):
            raise _WorkerCrashed(f"code de sortie {result.returncode}")

        import torch
        return torch.from_numpy(np.load(out_path))


def separate(source: str | Audio, model: str = "htdemucs",
             device: str = "auto", shifts: int = 0,
             overlap: float = 0.25, progress: bool = True) -> Stems:
    """Sépare un morceau en 4 stems.

    `shifts` > 0 relance la séparation sur plusieurs décalages temporels et
    moyenne les résultats : la qualité monte un peu, le temps de calcul est
    multiplié d'autant. 0 ou 1 suffisent dans la plupart des cas.

    `model` : "htdemucs" (défaut, rapide et solide), "htdemucs_ft" (version
    affinée, 4× plus lente et un peu plus propre), "htdemucs_6s" (ajoute des
    stems piano et guitare).
    """
    if not is_available():
        raise RuntimeError(
            "Demucs n'est pas installé.\n"
            "  pip install demucs\n"
            "Il tirera PyTorch au passage (~2,5 Go)."
        )

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    audio = load(source) if isinstance(source, str) else source
    info = pick(device)

    if model not in _MODEL_CACHE:
        _MODEL_CACHE[model] = get_model(model)
    net = _MODEL_CACHE[model]
    net.eval()

    # Demucs attend du 44,1 kHz stéréo, en (batch, channels, samples).
    stereo = audio.to_stereo()
    tensor = torch.from_numpy(stereo.data).unsqueeze(0)

    # Demucs normalise en interne sur la moyenne/écart-type du morceau ;
    # on reproduit ce pré-traitement pour rester fidèle à l'entraînement.
    ref = tensor.mean(dim=1, keepdim=True)
    mean, std = ref.mean(), ref.std().clamp(min=1e-8)
    tensor = (tensor - mean) / std

    target = info.torch_device
    if info.kind == "directml":
        # Isolé dans un sous-processus : voir _apply_model_isolated pour le
        # pourquoi (abort natif hors de portée d'un except Python).
        try:
            sources = _apply_model_isolated(model, tensor, info.kind, shifts, overlap)
        except _WorkerCrashed as exc:
            print(f"[separate] directml a planté ({exc}), reprise sur CPU.")
            net.to("cpu")
            sources = apply_model(net, tensor.to("cpu"), device="cpu",
                                  shifts=shifts, split=True, overlap=overlap,
                                  progress=progress)
    else:
        try:
            net.to(target)
            sources = apply_model(
                net, tensor.to(target), device=target,
                shifts=shifts, split=True, overlap=overlap, progress=progress,
            )
        except Exception as exc:
            if info.kind == "cpu":
                raise
            print(f"[separate] {info.kind} a échoué ({type(exc).__name__}), "
                  f"reprise sur CPU.")
            net.to("cpu")
            sources = apply_model(net, tensor.to("cpu"), device="cpu",
                                  shifts=shifts, split=True, overlap=overlap,
                                  progress=progress)

    sources = (sources * std + mean).squeeze(0).cpu().numpy()

    out = {}
    for name, buffer in zip(net.sources, sources):
        out[name] = Audio(np.ascontiguousarray(buffer.astype(np.float32)), audio.sr)

    silent = Audio(np.zeros((2, audio.n_samples), dtype=np.float32), audio.sr)
    return Stems(
        drums=out.get("drums", silent),
        bass=out.get("bass", silent),
        other=out.get("other", silent),
        vocals=out.get("vocals", silent),
        model=model,
    )


def _worker_main(argv: list[str]) -> int:
    """Point d'entrée du sous-processus isolé, voir _apply_model_isolated.

    Invoqué en interne via `python -m remixlab.separate --worker ...` — pas
    une commande destinée à l'utilisateur.
    """
    in_path, out_path, model, device_kind, shifts, overlap = argv

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    tensor = torch.from_numpy(np.load(in_path))
    info = pick(device_kind)
    net = get_model(model)
    net.eval()
    net.to(info.torch_device)

    sources = apply_model(
        net, tensor.to(info.torch_device), device=info.torch_device,
        shifts=int(shifts), split=True, overlap=float(overlap), progress=True,
    )
    np.save(out_path, sources.cpu().numpy())
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        raise SystemExit(_worker_main(sys.argv[2:]))
