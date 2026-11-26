"""QuizGen AI entry point. Run: python app.py"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry: student material stays private

from hf_space import register_zerogpu_placeholder

register_zerogpu_placeholder()  # does nothing unless the ZEROGPU_PLACEHOLDER Space variable is set; must precede gradio

import gradio as gr

from config import settings
from frontend.layout import build_app

CSS = (Path(__file__).parent / "frontend" / "styles.css").read_text(encoding="utf-8")
THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

# The design is a light dashboard; stop Gradio switching components to dark mode from the OS preference.
HEAD = ("<script>(function(){var u=new URL(location.href);if(!u.searchParams.has('__theme'))"
        "{u.searchParams.set('__theme','light');location.replace(u.toString());}})();</script>")

demo = build_app()

SERVER_OPTIONS = dict(
    max_file_size=f"{settings.max_pdf_mb}mb",  # refuse oversized uploads before they reach disk
    enable_monitoring=False,  # no /monitoring endpoint on a public server
    ssr_mode=False,  # no extra Node server: less memory on a small CPU host
)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4, max_size=40).launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),  # Render / HF Spaces assign the port
        theme=THEME,
        css=CSS,
        head=HEAD,
        **SERVER_OPTIONS,
    )
