# Gradio layout adapted from reference_code/MotionGPT3/app.py with project-specific HOI routes.
from __future__ import annotations

from collections.abc import Sequence

from .runtime import UnifiedHOIDemoRuntime


APP_TITLE = "Harnessing Coupled Stream Completion for Human–Object Interaction Modeling."
APP_SUBTITLE = "TRACE"


COMPLETION_ROUTES = (
    ("Body + Hand → Object", "body_hand_to_object"),
    ("Body + Object → Hand", "body_object_to_hand"),
    ("Hand + Object → Body", "hand_object_to_body"),
)

COMPLETION_LEGEND = """
<div class="completion-legend" aria-label="Stream completion color legend">
  <span><i style="background:#D0D4D5"></i>Observed stream</span>
  <span><i style="background:#E9A8AF"></i>Completed object</span>
  <span><i style="background:#D982AF"></i>Completed hands</span>
  <span><i style="background:#78B9B3"></i>Completed body</span>
</div>
"""


CSS = """
:root {
  --hoi-ink: #1f2933;
  --hoi-muted: #66727f;
  --hoi-line: #d9e0e6;
  --hoi-teal: #147d82;
  --hoi-coral: #b85c4c;
  --hoi-surface: #f7f9fa;
}
.gradio-container { max-width: 1240px !important; color: var(--hoi-ink); }
#app-title h1 {
  color: #ffffff !important;
  font-size: 20px;
  line-height: 1.3;
  margin: 0;
  letter-spacing: 0;
}
#app-title p,
#app-title .prose p {
  color: #ffffff !important;
  font-size: 14px;
  font-weight: 600;
  margin-top: 4px;
}
.tool-panel { border: 1px solid var(--hoi-line); border-radius: 6px; padding: 12px; background: white; }
.media-panel { min-height: 520px; }
.primary-action button { background: var(--hoi-teal) !important; border-color: var(--hoi-teal) !important; }
.answer-panel {
  border-left: 3px solid var(--hoi-coral);
  padding-left: 12px;
  min-height: 72px;
  background: #ffffff !important;
  color: var(--hoi-ink) !important;
}
.answer-panel .prose,
.answer-panel .prose p,
.answer-panel .prose li,
.answer-panel .prose strong,
.answer-panel .prose em,
.answer-panel .md,
.answer-panel .md p {
  color: var(--hoi-ink) !important;
}
.answer-panel .prose a,
.answer-panel .md a { color: var(--hoi-teal) !important; }
.answer-panel code { color: var(--hoi-ink) !important; background: var(--hoi-surface) !important; }
#hoi-answer {
  --body-text-color: var(--hoi-ink);
  --block-label-text-color: var(--hoi-ink);
  color: var(--hoi-ink) !important;
  background: #ffffff !important;
}
#hoi-answer .prose {
  --tw-prose-body: var(--hoi-ink);
  --tw-prose-headings: var(--hoi-ink);
  --tw-prose-lead: var(--hoi-ink);
  --tw-prose-bold: var(--hoi-ink);
  --tw-prose-bullets: var(--hoi-ink);
  --tw-prose-counters: var(--hoi-ink);
  color: var(--hoi-ink) !important;
}
#hoi-answer :is(p, span, div, li, strong, em) { color: var(--hoi-ink) !important; }
#hoi-answer a { color: var(--hoi-teal) !important; }
#hoi-answer ::selection { color: #ffffff !important; background: #2878c8 !important; }
.metadata-panel {
  background: #ffffff !important;
  border: 1px solid var(--hoi-line);
  border-radius: 6px;
  color: var(--hoi-ink) !important;
  padding: 8px 10px;
}
.metadata-panel .prose,
.metadata-panel .prose :is(p, span, div, li, strong, em),
.metadata-panel .md,
.metadata-panel .md :is(p, span, div, li, strong, em) {
  color: var(--hoi-ink) !important;
}
.metadata-panel a { color: var(--hoi-teal) !important; }
.completion-legend {
  background: #ffffff !important;
  border: 1px solid var(--hoi-line);
  border-radius: 6px;
  color: var(--hoi-ink) !important;
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  padding: 9px 10px;
}
.completion-legend span {
  color: var(--hoi-ink) !important;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
}
.completion-legend i { width: 13px; height: 13px; border: 1px solid #8c959d; border-radius: 3px; }
footer { display: none !important; }
"""


def build_demo(runtime: UnifiedHOIDemoRuntime):
    try:
        import gradio as gr
    except ImportError as error:
        raise ImportError(
            "Install requirements.txt to run the Unified HOI app"
        ) from error

    sample_choices = runtime.catalog.sample_choices
    object_choices = runtime.catalog.object_choices
    if not sample_choices or not object_choices:
        raise RuntimeError("The configured test split does not contain demo samples")
    initial_object = object_choices[0][1]
    generation_captions = runtime.catalog.generation_caption_choices(initial_object)

    with gr.Blocks(css=CSS, title=APP_SUBTITLE) as demo:
        gr.Markdown(
            f"# {APP_TITLE}\n{APP_SUBTITLE}",
            elem_id="app-title",
        )
        with gr.Tabs():
            with gr.Tab("Generate HOI"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_classes="tool-panel"):
                        generation_object = gr.Dropdown(
                            choices=object_choices,
                            value=initial_object,
                            label="Object geometry",
                        )
                        generation_text = gr.Dropdown(
                            choices=generation_captions,
                            value=generation_captions[0],
                            label="Text",
                            filterable=True,
                        )
                        with gr.Row():
                            generation_frames = gr.Slider(
                                30,
                                runtime.settings.max_frames,
                                value=min(120, runtime.settings.max_frames),
                                step=1,
                                label="Frames",
                            )
                            generation_seed = gr.Number(
                                value=2026, precision=0, label="Seed"
                            )
                        generation_steps = gr.Slider(
                            8,
                            64,
                            value=runtime.settings.flow_steps,
                            step=1,
                            label="Flow steps",
                        )
                        generate_button = gr.Button(
                            "Generate",
                            variant="primary",
                            elem_classes="primary-action",
                        )
                        generation_archive = gr.File(
                            label="HOI archive", interactive=False
                        )
                        generation_metadata = gr.Markdown(
                            elem_classes="metadata-panel"
                        )
                    with gr.Column(scale=7, elem_classes=["tool-panel", "media-panel"]):
                        generation_video = gr.Video(
                            label="Generated HOI", autoplay=True, loop=True
                        )

            with gr.Tab("Complete HOI"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_classes="tool-panel"):
                        completion_source = gr.Radio(
                            choices=("Test sequence", "Upload .npz"),
                            value="Test sequence",
                            label="Source",
                        )
                        completion_sample = gr.Dropdown(
                            choices=sample_choices,
                            value=sample_choices[0][1],
                            label="Sequence",
                        )
                        completion_upload = gr.File(
                            label="HOI archive",
                            file_types=[".npz"],
                            type="filepath",
                            visible=False,
                        )
                        completion_route = gr.Dropdown(
                            choices=COMPLETION_ROUTES,
                            value=COMPLETION_ROUTES[0][1],
                            label="Completion route",
                        )
                        with gr.Row():
                            completion_seed = gr.Number(
                                value=2026,
                                precision=0,
                                label="Seed",
                            )
                            completion_steps = gr.Slider(
                                8,
                                64,
                                value=runtime.settings.flow_steps,
                                step=1,
                                label="Flow steps",
                            )
                        completion_button = gr.Button(
                            "Complete HOI",
                            variant="primary",
                            elem_classes="primary-action",
                        )
                        gr.HTML(COMPLETION_LEGEND)
                        completion_archive = gr.File(
                            label="Completed HOI archive",
                            interactive=False,
                        )
                        completion_metadata = gr.Markdown(
                            elem_classes="metadata-panel"
                        )
                    with gr.Column(scale=7, elem_classes=["tool-panel", "media-panel"]):
                        completion_video = gr.Video(
                            label="Completed HOI",
                            autoplay=True,
                            loop=True,
                        )

            with gr.Tab("Understand HOI"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_classes="tool-panel"):
                        source = gr.Radio(
                            choices=("Test sequence", "Upload .npz"),
                            value="Test sequence",
                            label="Source",
                        )
                        sample = gr.Dropdown(
                            choices=sample_choices,
                            value=sample_choices[0][1],
                            label="Sequence",
                        )
                        upload = gr.File(
                            label="HOI archive",
                            file_types=[".npz"],
                            type="filepath",
                            visible=False,
                        )
                        load_button = gr.Button(
                            "Describe HOI",
                            variant="primary",
                            elem_classes="primary-action",
                        )
                        input_metadata = gr.Markdown(
                            elem_classes="metadata-panel"
                        )
                        with gr.Column(elem_classes="answer-panel"):
                            answer = gr.Markdown(elem_id="hoi-answer")
                    with gr.Column(scale=7, elem_classes=["tool-panel", "media-panel"]):
                        input_video = gr.Video(
                            label="HOI input", autoplay=True, loop=True
                        )

            with gr.Tab("General Chat"):
                chatbot = gr.Chatbot(
                    label="LLaDA",
                    type="messages",
                    height=520,
                    elem_classes="tool-panel",
                )
                with gr.Row():
                    chat_input = gr.Textbox(
                        label="Message",
                        show_label=False,
                        placeholder="Message LLaDA",
                        container=False,
                        scale=8,
                    )
                    send_button = gr.Button(
                        "Send",
                        variant="primary",
                        scale=1,
                        elem_classes="primary-action",
                    )
                    gr.ClearButton([chat_input, chatbot], value="Clear", scale=1)

        def run_generation(
            text: str, object_index: str, frames: float, seed: float, steps: float
        ):
            try:
                return runtime.generate(
                    text, object_index, int(frames), int(seed), int(steps)
                )
            except Exception as error:
                raise gr.Error(str(error)) from error

        def choose_source(value: str):
            return gr.update(visible=value == "Test sequence"), gr.update(
                visible=value == "Upload .npz"
            )

        def choose_generation_object(object_index: str):
            captions = runtime.catalog.generation_caption_choices(object_index)
            return gr.update(choices=captions, value=captions[0])

        def load_hoi(value: str, sample_index: str, upload_path: str | None):
            try:
                return runtime.prepare_understanding(value, sample_index, upload_path)
            except Exception as error:
                raise gr.Error(str(error)) from error

        def run_completion(
            value: str,
            sample_index: str,
            upload_path: str | None,
            task_name: str,
            seed: float,
            steps: float,
        ):
            try:
                return runtime.complete(
                    value,
                    sample_index,
                    upload_path,
                    task_name,
                    int(seed),
                    int(steps),
                )
            except Exception as error:
                raise gr.Error(str(error)) from error

        def chat(message: str, history: Sequence[object] | None):
            try:
                response = runtime.chat(message, history)
            except Exception as error:
                raise gr.Error(str(error)) from error
            messages = list(history or ())
            messages.extend(
                (
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": response},
                )
            )
            return "", messages

        generate_button.click(
            run_generation,
            inputs=[
                generation_text,
                generation_object,
                generation_frames,
                generation_seed,
                generation_steps,
            ],
            outputs=[generation_video, generation_archive, generation_metadata],
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        generation_object.change(
            choose_generation_object,
            inputs=generation_object,
            outputs=generation_text,
            queue=False,
        )
        completion_source.change(
            choose_source,
            inputs=completion_source,
            outputs=[completion_sample, completion_upload],
            queue=False,
        )
        completion_button.click(
            run_completion,
            inputs=[
                completion_source,
                completion_sample,
                completion_upload,
                completion_route,
                completion_seed,
                completion_steps,
            ],
            outputs=[
                completion_video,
                completion_archive,
                completion_metadata,
            ],
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        source.change(
            choose_source, inputs=source, outputs=[sample, upload], queue=False
        )
        load_button.click(
            load_hoi,
            inputs=[source, sample, upload],
            outputs=[input_video, input_metadata, answer],
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        send_button.click(
            chat,
            inputs=[chat_input, chatbot],
            outputs=[chat_input, chatbot],
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        chat_input.submit(
            chat,
            inputs=[chat_input, chatbot],
            outputs=[chat_input, chatbot],
            concurrency_id="gpu",
            concurrency_limit=1,
        )
    return demo
