from __future__ import annotations

from PIL import Image
import torch
from torchvision import transforms

from .config import AppConfig, ArtifactError


class TumorClassifier:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.names = config.class_names
        self.transform = transforms.Compose(
            [
                transforms.Resize((config.img_size, config.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.mean, std=config.std),
            ]
        )
        try:
            self.model = torch.jit.load(str(config.model_path), map_location="cpu")
        except Exception as exc:
            raise ArtifactError(f"Gagal memuat model_scripted.pt: {exc}") from exc
        self.model.eval()

    def predict(self, image: Image.Image) -> dict[str, float]:
        if not isinstance(image, Image.Image):
            raise TypeError("predict() menerima PIL.Image.")

        x = self.transform(image.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0].cpu()

        return {name: float(probs[index]) for index, name in enumerate(self.names)}
