import gradio as gr


def greet(name: str):
    return f"Hello {name}"


app = gr.Interface(
    fn=greet,
    inputs=gr.Textbox(label="Nama"),
    outputs=gr.Textbox(label="Sapa"),
    title="Say hello from rillah",
)

if __name__ == "__main__":
    app.launch()
