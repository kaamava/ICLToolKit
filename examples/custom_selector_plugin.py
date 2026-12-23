"""Use a custom selector directly or through the registry."""

from __future__ import annotations

from collections.abc import Sequence

from icltoolkit import (
    BankView,
    DemoBank,
    ICLPipeline,
    MockBackend,
    Query,
    Session,
    default_registry,
)
from icltoolkit.data.sources import JsonlDataSource
from icltoolkit.sample_data import get_sample_path


class LengthClosestSelector:
    """Rank demos by the difference in text length from the query."""

    name = "length_closest"

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> Sequence[str]:
        q_len = len(query.text)
        ranked = sorted(
            bank_view.all(),
            key=lambda demo: (abs(len(demo.text) - q_len), demo.id),
        )
        return [d.id for d in ranked[:k]]


# Registration makes the selector available to YAML recipes.
default_registry.register("selector", "length_closest", LengthClosestSelector)


def main() -> None:
    samples = JsonlDataSource(get_sample_path("text_bank.jsonl"), name="support").load()
    bank = DemoBank.from_records(samples, name="plugin_demo_bank")

    pipeline = ICLPipeline(
        bank=bank,
        selector=LengthClosestSelector(),
        backend=MockBackend(strategy="copy_first_demo"),
    )
    episode = pipeline.prepare(text="客户请求：我想查询包裹物流轨迹。", k=2, seed=42)
    preview = pipeline.preview(episode)
    pred = pipeline.predict(episode)
    print("Direct plugin selected demos:", episode.demo_ids)
    print("Preview request fingerprint:", preview.request_fingerprint)
    print("Prediction:", pred.prediction)

    session = Session(
        bank=bank,
        selector={"type": "length_closest"},
        backend={"type": "mock", "strategy": "copy_first_demo"},
    )
    plan = session.plan([{"id": "q_demo", "text": "客户请求：请帮我开电子发票。"}], k=2, seed=42)
    print("Registry plugin selected demos:", plan.episodes[0].demo_ids)


if __name__ == "__main__":
    main()
