"""Inspect both interventions on a tiny random decoder without downloading weights."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from icltoolkit import SteeringModel


def tokens(*ids):
    return {"input_ids": torch.tensor([ids])}


def main():
    torch.manual_seed(101)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=35,
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=80,
        )
    ).eval()
    engine = SteeringModel(model, model_id="tiny-llama-seed101")
    # Token 5 is the answer delimiter. Token 9 is an independent probe.
    task = engine.task_vector([tokens(3, 5, 4, 7, 5, 8, 9, 5)], layer=1)
    icv = engine.in_context_vector([(tokens(3), tokens(4)), (tokens(7), tokens(8))])
    query = tokens(11, 5)

    with torch.inference_mode():
        baseline = model(**query).logits[0, -1]
        for vector in (task, icv):
            with engine.apply(vector, strength=1.0):
                changed = model(**query).logits[0, -1]
            delta = (changed - baseline).abs().max().item()
            print(f"{vector.method}  shape={vector.values.shape}  max_logit_change={delta:.6f}")
            torch.testing.assert_close(model(**query).logits[0, -1], baseline)
            assert delta > 0


if __name__ == "__main__":
    main()
