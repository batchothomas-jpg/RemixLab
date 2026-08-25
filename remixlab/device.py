"""Détection du meilleur backend de calcul disponible.

Le cas AMD sous Windows est particulier, d'où ce module dédié. Trois chemins
existent, du plus rapide au plus lent :

1. **ROCm** — AMD fournit depuis 2025 des roues PyTorch natives pour Windows,
   mais uniquement pour les Radeon RX 9070/9060, RX 7900 XTX, les Radeon PRO
   W7900 et les Ryzen AI. Sur ces cartes, `torch.cuda.is_available()` renvoie
   vrai (ROCm réutilise l'API CUDA) et tout fonctionne comme sur NVIDIA.
2. **DirectML** — `torch-directml` fait tourner PyTorch sur n'importe quel GPU
   Direct3D 12, donc sur toutes les Radeon. La couverture des opérateurs est
   incomplète : Demucs passe, les gros modèles de diffusion souvent non.
3. **CPU** — toujours disponible, plus lent mais sans surprise.

`pick()` essaie dans cet ordre et retombe proprement.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeviceInfo:
    kind: str          # "cuda" | "rocm" | "directml" | "mps" | "cpu"
    torch_device: object   # à passer à .to()
    name: str
    note: str = ""

    def __str__(self) -> str:
        return f"{self.name} [{self.kind}]"


_CACHE: dict[str, DeviceInfo] = {}


def pick(prefer: str = "auto", verbose: bool = False) -> DeviceInfo:
    """Renvoie le device à utiliser.

    `prefer` accepte "auto", "gpu", "directml" ou "cpu" pour forcer un choix.
    """
    key = prefer.lower()
    if key in _CACHE:
        return _CACHE[key]

    info = _detect(key)
    _CACHE[key] = info
    if verbose:
        print(f"Calcul sur : {info}" + (f"\n  {info.note}" if info.note else ""))
    return info


def _detect(prefer: str) -> DeviceInfo:
    try:
        import torch
    except ImportError:
        return DeviceInfo("cpu", "cpu", "CPU (PyTorch absent)",
                          "Installe PyTorch pour la séparation de stems : "
                          "pip install torch")

    if prefer == "cpu":
        return DeviceInfo("cpu", torch.device("cpu"), "CPU (forcé)")

    # 1. CUDA / ROCm
    if prefer in ("auto", "gpu") and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        is_rocm = bool(getattr(torch.version, "hip", None))
        return DeviceInfo(
            "rocm" if is_rocm else "cuda",
            torch.device("cuda"),
            name,
            "ROCm actif : PyTorch parle à la Radeon via l'API CUDA."
            if is_rocm else "",
        )

    # 2. DirectML
    if prefer in ("auto", "gpu", "directml"):
        try:
            import torch_directml

            if torch_directml.is_available():
                index = torch_directml.default_device()
                return DeviceInfo(
                    "directml",
                    torch_directml.device(index),
                    torch_directml.device_name(index),
                    "DirectML : bon pour Demucs, insuffisant pour les modèles "
                    "de diffusion (opérateurs manquants).",
                )
        except Exception:
            pass

    # 3. Apple Silicon, au cas où le projet voyage
    if prefer in ("auto", "gpu") and getattr(torch.backends, "mps", None) \
            and torch.backends.mps.is_available():
        return DeviceInfo("mps", torch.device("mps"), "Apple Silicon (MPS)")

    return DeviceInfo(
        "cpu", torch.device("cpu"), "CPU",
        "Aucun backend GPU détecté. Pour une Radeon sous Windows : "
        "pip install torch-directml, ou les roues ROCm d'AMD si ta carte est "
        "dans la liste supportée.",
    )


def report() -> str:
    """Diagnostic lisible — pratique pour vérifier une installation."""
    lines = ["=== RemixLab · matériel ==="]
    try:
        import torch

        lines.append(f"PyTorch      : {torch.__version__}")
        lines.append(f"CUDA/ROCm    : {torch.cuda.is_available()}"
                     + (f"  (HIP {torch.version.hip})"
                        if getattr(torch.version, "hip", None) else ""))
    except ImportError:
        lines.append("PyTorch      : absent")

    try:
        import torch_directml

        lines.append(f"DirectML     : {torch_directml.is_available()}")
    except ImportError:
        lines.append("DirectML     : absent (pip install torch-directml)")

    info = pick()
    lines.append(f"Choix retenu : {info}")
    if info.note:
        lines.append(f"  → {info.note}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
