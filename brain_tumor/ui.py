from __future__ import annotations

from pathlib import Path

import gradio as gr
from PIL import Image

from .inference import TumorClassifier

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def _gambar_hasil() -> list[tuple[str, str]]:
    return [
        (str(path), path.stem.replace("_", " ").title())
        for path in sorted(FIGURES_DIR.glob("*.png"))
    ]


def build_app(classifier: TumorClassifier) -> gr.Blocks:
    def predict(image: Image.Image | None) -> dict[str, float]:
        if image is None:
            return {}
        return classifier.predict(image)

    def ganti_halaman(pilihan: str):
        return (
            gr.update(visible=pilihan == "Prediksi"),
            gr.update(visible=pilihan == "Visualisasi"),
            gr.update(visible=pilihan == "Tentang"),
        )

    with gr.Blocks() as demo:
        with gr.Sidebar(label="Menu", width=260, open=True, position="left"):
            gr.Markdown(
                """
                ## Brain Tumor CNN
                EfficientNet-B0 · 4 kelas MRI
                """
            )
            halaman = gr.Radio(
                choices=["Prediksi", "Visualisasi", "Tentang"],
                value="Prediksi",
                label="Halaman",
            )
            gr.Markdown(
                "Demo, bukan diagnosis klinis. Macro-F1 ≈ 0,75; glioma recall ≈ 0,25."
            )

        with gr.Group(visible=True) as prediksi_page:
            gr.Markdown("# Klasifikasi Tumor Otak dari Citra MRI")
            gr.Markdown("Unggah citra MRI lalu lihat probabilitas tiap kelas.")
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(type="pil", label="Citra MRI")
                with gr.Column():
                    label_output = gr.Label(
                        num_top_classes=4, label="Probabilitas kelas"
                    )
            image_input.change(
                fn=predict,
                inputs=image_input,
                outputs=label_output,
                api_name="predict",
            )

        with gr.Group(visible=False) as visualisasi_page:
            gr.Markdown("## Visualisasi")
            gr.Markdown(
                """
                Grafik di bawah ini diambil dari output notebook di Kaggle: distribusi data,
                contoh citra, sample batch, kurva training, confusion matrix, dan prediksi salah.
                """
            )
            gr.Gallery(
                value=_gambar_hasil(),
                label="Hasil EDA dan evaluasi",
                columns=2,
                object_fit="contain",
                interactive=False,
                container=False,
                height=600,
            )

        with gr.Group(visible=False) as tentang_page:
            gr.Markdown(
                """
                ## Tentang model

                Model final memakai EfficientNet-B0 pretrained ImageNet (4.012.672 parameter).
                Baseline-nya adalah ResNet-18 (11.178.564 parameter), dilatih dengan konfigurasi
                identik di Kaggle.

                | Model | Best val macro-F1 | Test accuracy | Test macro-F1 |
                | --- | ---: | ---: | ---: |
                | EfficientNet-B0 | 0,9875 | 0,7766 | 0,7485 |
                | ResNet-18 | 0,9777 | 0,7792 | 0,7564 |

                EffNet dipakai karena lebih ringan dan val lebih tinggi. ResNet unggul 0,0079 di
                test, tapi selisih itu sebesar variasi antar-run.

                Folder `Testing/` berdistribusi citra berbeda dari `Training/`, sehingga terjadi
                penurunan nilai dari val ke test. Model ini belum layak untuk diagnosis klinis.
                """
            )
            gr.Markdown(
                """
                **Keterbatasan:** aplikasi ini untuk demo, bukan diagnosis klinis.
                Test macro-F1 EfficientNet-B0 sekitar 0,75 dan recall `glioma_tumor` sekitar 0,25,
                sekitar 75 dari 100 kasus glioma bisa terlewat. Tetap konsultasikan hasil
                pemeriksaan kepada tenaga medis.
                """
            )

        halaman.change(
            fn=ganti_halaman,
            inputs=halaman,
            outputs=[prediksi_page, visualisasi_page, tentang_page],
            api_visibility="private",
        )

    return demo
