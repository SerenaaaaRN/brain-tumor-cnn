import gradio as gr

from brain_tumor.config import load_config
from brain_tumor.inference import TumorClassifier
from brain_tumor.ui import build_app

classifier = TumorClassifier(load_config())
demo = build_app(classifier)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Neon())
