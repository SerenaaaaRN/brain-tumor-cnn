# Brain Tumor CNN

Klasifikasi 4 kelas tumor otak dari citra MRI: `glioma_tumor`, `meningioma_tumor`, `no_tumor`, dan `pituitary_tumor`. Training dijalankan di Kaggle; repo ini berisi kode notebook, artifact pendukung, dan aplikasi Gradio untuk inference.

## Visual

### Antarmuka Aplikasi

![Tampilan Antarmuka Gradio Brain Tumor CNN](static/ui.png)

### Video Demo

![Video Demo Aplikasi Brain Tumor CNN](static/demo.gif)

## Hasil

| Model           |     Params | Best val macro-F1 | Best epoch | Test accuracy | Test macro-F1 |
| --------------- | ---------: | ----------------: | ---------: | ------------: | ------------: |
| EfficientNet-B0 |  4.012.672 |            0,9875 |         16 |        0,7766 |        0,7485 |
| ResNet-18       | 11.178.564 |            0,9777 |         10 |        0,7792 |        0,7564 |

EfficientNet-B0 dipakai sebagai model final karena ~2,8x lebih ringan dan val macro-F1 lebih tinggi. ResNet unggul 0,0079 di test, tapi selisih itu sebesar variasi antar-run, jadi kedua model dibaca setara.

## Struktur

```text
main.py                 entry point Gradio
brain_tumor/
  config.py             baca artifact + AppConfig + ArtifactError
  inference.py          TorchScript, transform, prediksi
  ui.py                 teks, layout, dan event Gradio
notebooks/              source of truth kode training
docs/                   materi dan slide presentasi
figures/                grafik hasil Kaggle
model/                  artifact training
```

## Menjalankan

1. Siapkan Python >= 3.12 dan `uv`.
2. `uv sync`
3. Letakkan artifact di folder `model/`: `model_scripted.pt`, `config.json`, `class_names.json`. File `.pt` sengaja tidak ikut repo karena sudah dikeluarkan dari history git — ambil dari output Kaggle atau GitHub Releases.
4. `uv run python main.py`

Aplikasi memakai sidebar dengan tiga halaman: Prediksi (upload gambar → 4 probabilitas kelas), Visualisasi (grafik dari folder `figures/`), dan Tentang (ringkasan model + disclaimer). Transform mengikuti `eval_tf`: `Resize((224, 224)) → ToTensor() → Normalize(mean, std)` dengan mean/std dari `config.json`. Model menghasilkan logits; softmax dilakukan di aplikasi.

## Keterbatasan

Aplikasi ini untuk demo, bukan diagnosis klinis. Test macro-F1 EfficientNet-B0 ≈ 0,75 dan recall `glioma_tumor` ≈ 0,25, sehingga sekitar 75 dari 100 kasus glioma bisa terlewat. Ada pula pergeseran distribusi antara folder `Training/` dan `Testing/`. Tetap konsultasikan hasil pemeriksaan kepada tenaga medis.
