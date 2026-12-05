from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
ARTIFACT_HINT = "Ambil model_scripted.pt dari output Kaggle atau Releases, lalu letakkan di folder model/."


class ArtifactError(Exception):
    pass


@dataclass(frozen=True)
class AppConfig:
    model_path: Path
    class_names: tuple[str, ...]
    img_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


def _read_json(path: Path) -> dict | list:
    if not path.is_file():
        raise ArtifactError(f"File {path.name} tidak ditemukan. {ARTIFACT_HINT}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_config(model_dir: Path = MODEL_DIR) -> AppConfig:
    model_path = model_dir / "model_scripted.pt"
    if not model_path.is_file():
        raise ArtifactError(f"model_scripted.pt tidak ditemukan. {ARTIFACT_HINT}")

    data = _read_json(model_dir / "config.json")
    names = _read_json(model_dir / "class_names.json")
    if not isinstance(data, dict) or not isinstance(names, list):
        raise ArtifactError("Format config.json / class_names.json tidak dikenali.")

    img_size = int(data["img_size"])
    num_classes = int(data["num_classes"])
    if len(names) != num_classes or not all(isinstance(n, str) for n in names):
        raise ArtifactError("Jumlah class_names tidak cocok dengan config.json.")

    mean = tuple(float(value) for value in data["mean"])
    std = tuple(float(value) for value in data["std"])
    if len(mean) != 3 or len(std) != 3:
        raise ArtifactError("mean dan std harus masing-masing 3 nilai (RGB).")

    return AppConfig(model_path, tuple(names), img_size, mean, std)
