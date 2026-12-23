"""Run text and image queries with the offline backend."""

from __future__ import annotations

from icltoolkit import (
    ContentPart,
    DemoBank,
    ICLPipeline,
    MockBackend,
    TextSimilaritySelector,
)
from icltoolkit.data.sources import JsonlDataSource
from icltoolkit.encoders.image import HistogramImageEncoder
from icltoolkit.retrieval import WeightedFusionSelector
from icltoolkit.sample_data import get_sample_path


def main() -> None:
    text_bank = DemoBank.from_records(
        JsonlDataSource(get_sample_path("text_bank.jsonl")).load(),
        name="quickstart_text",
    )
    text_pipe = ICLPipeline(
        bank=text_bank,
        selector=TextSimilaritySelector(),
        backend=MockBackend(strategy="copy_first_demo"),
    )
    ep_text = text_pipe.prepare(text="客户请求：我想查一下订单物流状态。", k=2, seed=42)
    rendered = text_pipe.preview(ep_text)  # Preview runs locally.
    pred = text_pipe.predict(ep_text)  # Prediction reuses the selected demos.
    print("[Text] Selected:", ep_text.demo_ids, "| Prediction:", pred.prediction)
    print("[Text] Prompt fingerprint:", rendered.request_fingerprint)

    mm_bank = DemoBank.from_records(
        JsonlDataSource(get_sample_path("mm_bank.jsonl")).load(),
        name="quickstart_mm",
    )
    mm_pipe = ICLPipeline(
        bank=mm_bank,
        selector=WeightedFusionSelector(image_encoder=HistogramImageEncoder(), image_weight=0.7, text_weight=0.3),
        backend=MockBackend(strategy="copy_first_demo"),
    )
    query_img = get_sample_path("images/red_circle_q.png")
    ep_mm = mm_pipe.prepare(
        image=query_img,
        question="What color and shape are shown in the image?",
        k=2,
        seed=42,
    )
    mm_preview = mm_pipe.preview(ep_mm, prompt_format="multi_turn_chat")
    mm_pred = mm_pipe.predict(ep_mm)
    print("[MM] Selected:", ep_mm.demo_ids, "| Prediction:", mm_pred.prediction)
    print("[MM] Image order:", mm_preview.image_order)

    ep_parts = mm_pipe.prepare(
        parts=[
            ContentPart.from_image(query_img),
            ContentPart.from_text("Describe the shape and color."),
        ],
        k=1,
    )
    print("[Parts] Episode fingerprint:", ep_parts.episode_fingerprint)


if __name__ == "__main__":
    main()
