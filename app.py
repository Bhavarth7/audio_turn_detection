"""Gradio entry point for the Shiprocket turn-detection demo."""

from __future__ import annotations

import gradio as gr

from turn_detection.baseline import predict_turn
from turn_detection.learned import learned_model_available, learned_model_metadata, predict_learned_turn


LEARNED_METADATA = learned_model_metadata()
DEFAULT_THRESHOLD = float(LEARNED_METADATA.get("threshold", 0.70))


def analyze(audio, threshold, backend="Auto"):
    try:
        use_learned = backend == "Learned Whisper" or (backend == "Auto" and learned_model_available())
        if use_learned:
            result = predict_learned_turn(audio, threshold)
        else:
            result = predict_turn(audio, threshold)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    color = "#16a34a" if result.decision == "COMPLETE" else "#d97706"
    action = "The assistant may respond." if result.decision == "COMPLETE" else "Wait for more speech."
    summary = f"""
<div class="decision-card" style="border-color:{color}">
  <div class="eyebrow">TURN DECISION</div>
  <div class="decision" style="color:{color}">{result.decision}</div>
  <div class="action">{action}</div>
  <div class="score">P(complete): <strong>{result.p_complete:.1%}</strong> · threshold: {result.threshold:.0%}</div>
</div>
"""
    details = {
        "p_complete": result.p_complete,
        "p_incomplete": result.p_incomplete,
        "threshold": result.threshold,
        "decision": result.decision,
        "duration_s": result.duration_s,
        "latency_ms": result.latency_ms,
        "backend": result.backend,
        "warning": result.warning,
        "acoustic_features": result.features,
    }
    return summary, details


CSS = """
.gradio-container { max-width: 940px !important; }
.hero { margin: 1rem 0 1.4rem; }
.hero h1 { margin-bottom: .3rem; }
.hero p { color: #64748b; max-width: 760px; }
.decision-card { border: 2px solid; border-radius: 16px; padding: 22px; text-align: center; background: rgba(255,255,255,.02); }
.eyebrow { font-size: 12px; letter-spacing: .16em; color: #64748b; font-weight: 700; }
.decision { font-size: 38px; line-height: 1.2; font-weight: 800; margin-top: 7px; }
.action { font-size: 18px; margin-top: 3px; }
.score { margin-top: 12px; color: #64748b; }
"""


with gr.Blocks(title="Audio Turn Detection") as demo:
    gr.HTML(
        """
        <div class="hero">
          <h1>Audio Turn Detection</h1>
          <p>At a pause, decide whether the speaker is finished or likely to continue. Designed for a voice-agent endpointing workflow—not as a replacement for VAD.</p>
        </div>
        """
    )
    with gr.Row():
        with gr.Column(scale=3):
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Record or upload the current user turn",
            )
            threshold_input = gr.Slider(
                minimum=0.50,
                maximum=0.95,
                value=DEFAULT_THRESHOLD,
                step=0.01,
                label="Completion threshold",
                info="Higher values interrupt the user less often, but may respond later.",
            )
            backend_input = gr.Dropdown(
                choices=["Auto", "Learned Whisper", "Heuristic"],
                value="Auto",
                label="Inference backend",
                info="Auto uses learned weights when available.",
            )
            analyze_button = gr.Button("Analyze turn", variant="primary")
        with gr.Column(scale=2):
            decision_output = gr.HTML("<div class='decision-card'>Record a clip to begin.</div>")
            details_output = gr.JSON(label="Prediction details")

    gr.Markdown(
        "**Current status:** Auto uses the locally trained frozen-Whisper endpoint classifier. "
        "It is a working safety-first teacher baseline (not yet the sub-50 ms distilled deployment model); "
        "the acoustic heuristic remains available only for comparison."
    )
    analyze_button.click(
        fn=analyze,
        inputs=[audio_input, threshold_input, backend_input],
        outputs=[decision_output, details_output],
    )


if __name__ == "__main__":
    demo.launch(css=CSS)
