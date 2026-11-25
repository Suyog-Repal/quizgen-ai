"""QuizGen AI entry point. Run: python app.py"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry: student material stays private

import gradio as gr

from frontend.layout import build_app

CSS = (Path(__file__).parent / "frontend" / "styles.css").read_text(encoding="utf-8")
THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

# The design is a light dashboard; stop Gradio switching components to dark mode from the OS preference.
HEAD = ("<script>(function(){var u=new URL(location.href);if(!u.searchParams.has('__theme'))"
        "{u.searchParams.set('__theme','light');location.replace(u.toString());}})();</script>")

demo = build_app()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),  # Render / HF Spaces assign the port
        theme=THEME,
        css=CSS,
        head=HEAD,
    )
