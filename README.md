# ICLToolKit

**English** · [简体中文](README.zh-CN.md)

**A Python toolkit for multimodal and text-only in-context learning.**

In-context learning (ICL) gives a model a few worked examples, called *demonstrations*, before it answers a new query. The answer can depend on which examples you choose, the order of the images, and how you format the conversation.

ICLToolKit records the query, ordered demonstrations, and prompt settings as an **Episode**. You can inspect the rendered prompt, change one example, or replay the same selection on another model. The same demonstration bank can also supply examples for supervised fine-tuning (SFT).

[Quickstart](#quickstart) · [Modules](#modules) · [Your own data](#your-own-data) · [Evaluation](#evaluation) · [Interpretability](#interpretability) · [Model APIs](#model-apis) · [VLMEvalKit](#vlmevalkit) · [SFT export](#sft-export) · [Agentic ICL](#agentic-icl) · [Release](#release)

## Release

| Version | What changed |
|---|---|
| **0.1.1** | **Base release.** Build multimodal and text demonstration banks, retrieve and edit examples, render prompts, and evaluate models through APIs or VLMEvalKit. Includes data leakage checks, request checkpoints, replay, diagnostics and SFT data export. |
| **0.1.2** | Added `icl explain`, paired interventions on images, text, answers and order, HTML reports and attention by token span. Improved VQA and multiple-choice scoring, TF-IDF retrieval and evaluation sweeps. |
| **0.2.0** | [Agentic ICL](#agentic-icl) adds an environment for revising demonstrations during inference, rule-based and model planners, feedback, call budgets and per-query trajectories. |

## Quickstart

Use Python 3.10 or newer. Run the commands from the root of a checkout or unpacked source distribution in a macOS or Linux shell. After installation, the offline recipes run on CPU without model downloads or API credentials.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
icl demo
```

### Change one thing and see the effect

The inspector opens at [localhost:8765](http://localhost:8765). The first query asks **“What color and shape are shown in the image?”** Here is the image order in the prompt.

| Demonstration 1 | Demonstration 2 | Query |
|:---:|:---:|:---:|
| ![Red circle](src/icltoolkit/sample_data/images/red_circle.png) | ![Yellow diamond](src/icltoolkit/sample_data/images/yellow_diamond.png) | ![A different red circle](src/icltoolkit/sample_data/images/red_circle_q.png) |
| `red circle` | `yellow diamond` | **?** |

1. Click **Run Predict**. The offline backend copies the first answer, so you get `red circle`.
2. Move the yellow diamond up with **↑**. Check the new image order in the prompt preview. The previous prediction is now stale.
3. Click **Run Predict** again. The answer changes to `yellow diamond`. Use **Save Version** to keep this ordering.

The fixed rule makes order changes easy to spot. Use a vision model to evaluate visual reasoning. Press **Ctrl+C** to stop the server.

### Run a text task

```bash
icl run recipes/offline.yaml -o "$PWD/runs/offline"
icl view runs/offline
```

The [two-shot recipe](recipes/offline.yaml) gives both customer requests the same first example. The mock backend gets **1 of 2 correct** (`accuracy: 0.5`, `coverage: 1.0`). `icl view` opens the saved run on port 8766. Use `icl demo --text` to edit the bundled text examples.

## Modules

| Task | Entry point | What you control |
|---|---|---|
| Build a demonstration bank | `DemoBank` · [data](src/icltoolkit/data/) | Mix datasets, filter splits and subsets, allocate counts, and exclude shared resources. |
| Retrieve examples | [Encoders](src/icltoolkit/encoders/) · [selectors](src/icltoolkit/retrieval/) | Choose embedding models, retrieval strategy, diversity, and presentation order. |
| Inspect a query | `ICLPipeline` · [prompts](src/icltoolkit/prompts/) · [UI](src/icltoolkit/ui/) | Preview messages, replace demos, check image order, and save edits. |
| Evaluate a batch | `Session` · [evaluation](src/icltoolkit/evaluation/) | Compare shot counts and seeds, resume requests, replay a plan, or rescore predictions. |
| Adapt examples during inference | `AgenticICLEnv` · [Agentic ICL](src/icltoolkit/agentic/) | Choose retrieval tools, edit examples, request feedback and inspect each decision. |
| Connect a model | [Backends](src/icltoolkit/backends/) · [VLMEvalKit adapter](src/icltoolkit/integrations/vlmevalkit/) | Use the offline mock, a compatible API, or a native benchmark model. |
| Diagnose behavior | [Diagnosis](src/icltoolkit/diagnosis/) | Measure the effect of individual examples, modalities and ordering. Inspect token-span attention for open models. |
| Prepare training data | [SFT generator](src/icltoolkit/training/) | Mix transformations, choose supervised turns, and validate exported records. |

### Reproduce the visual example in Python

```python
from icltoolkit import Session
from icltoolkit.services.session import load_queries_from_config

session, config = Session.from_config("recipes/eval.yaml")
queries, labels = load_queries_from_config(config)
pipe = session.pipeline
episode = pipe.prepare(query=queries[0], k=2, seed=42)
swapped = pipe.reorder_demos(episode, episode.demo_ids[::-1])

for item in (episode, swapped):
    prompt = pipe.preview(item)
    print(item.demo_ids, len(prompt.image_order), pipe.predict(item).prediction)
```

```text
('mm_d1', 'mm_d4') 3 red circle
('mm_d4', 'mm_d1') 3 yellow diamond
```

`prepare` selects examples. `preview` renders them locally. `predict` uses the frozen selection. For a batch, use `plan = session.plan(queries, k=2, seed=42)` and `session.evaluate(plan, labels=labels)`. See the [Python walkthrough](examples/quickstart.py) for direct text, image, and interleaved inputs.

## Your own data

Save these three lines as `shapes.jsonl` in the project root. They use bundled images so you can run the example before replacing them with your own files.

```jsonl
{"id":"blue-1","split":"train","image":"sample://images/blue_square.png","question":"What shape is this?","answer":"square"}
{"id":"red-1","split":"train","image":"sample://images/red_circle.png","question":"What shape is this?","answer":"circle"}
{"id":"blue-2","split":"eval","image":"sample://images/blue_square_q.png","question":"What shape is this?","answer":"square"}
```

Save the following as `shapes.yaml` beside the data file.

```yaml
bank:
  name: shapes
  sources:
    - {name: examples, path: shapes.jsonl, split: train}
queries: {path: shapes.jsonl, split: eval}
selector: {type: image_sim, image_encoder: histogram}
prompt: {format: single_turn_interleaved, add_instruction: true}
backend: {type: mock, strategy: copy_first_demo}
evaluation: {k: 1, seed: 42, scorer: exact_match}
```

```bash
icl run shapes.yaml -o "$PWD/runs/shapes"
```

The image selector retrieves `blue-1` for `blue-2`. The mock backend returns `square`. Use the same layout for your own dataset.

- For **text and image inputs**, use `text` for text alone, `image` for one file, `images` for several, or `parts` for explicit interleaving. Relative image paths start at the JSONL file's directory. Demonstrations need an `answer`. Query answers are optional and kept separate for scoring.
- For **data isolation**, use unique query IDs. When sources or splits reuse a demo ID, the bank qualifies the conflicting IDs as `source::split::id` and retains the local ID for exclusion checks. Use a common `group_id` for pages or crops from one document. The toolkit also checks individual local image contents. Use stable URLs or explicit image IDs for remote media.
- For **mixed banks**, use `bank.sources` to filter by `split`, `subset`, or `ids`. The same filters and sampling options work with a single `bank.path`. Choose one of `count`, `fraction`, or `ratio` per source. Ratios require `total_size`. The [mixed-bank recipe](recipes/bank.yaml) reserves 2 of 12 slots, then splits the remaining 10 in a 7:3 ratio.

```bash
icl bank build recipes/bank.yaml -o "$PWD/runs/bank"
```

Reuse the saved bank with `bank: {load_path: runs/bank}` in a root-level recipe. The bank directory contains `bank.jsonl` and `manifest.json`.

### Selection and prompt format

| Goal | `selector.type` |
|---|---|
| Compare against a baseline or pin specific examples | `random`, `fixed`, `manual` |
| Rank by text, image, or a weighted combination | `text_sim`, `image_sim`, `weighted_fusion` |
| Retrieve by image, then rerank by question | `mmices` |
| Reduce redundancy with maximal marginal relevance | `diversity` |
| Allocate examples by source for each query | `quota` |

Check `actual_k` and `shortfall` in the plan when filtering leaves too few candidates. To add your own ranking method, see the [custom selector example](examples/custom_selector_plugin.py).

Per-query quotas must add up to the requested shot count. For TF-IDF, set `selector: {type: text_sim, text_encoder: tfidf, cache_dir: .icltoolkit_cache}`. Fitting uses only eligible demonstration text. The cache stores the vocabulary and IDF weights separately for each corpus.

The offline recipes use `histogram` and `hash`. Visual selectors default to `openai/clip-vit-large-patch14` when no image encoder is specified. Run `python -m pip install ".[vision]"` for CLIP. Use `.[text]` for Sentence Transformers and `.[faiss]` for FAISS. Model weights may download on first use.

| `prompt.format` | How the model receives two demonstrations |
|---|---|
| `single_turn_interleaved` (default) | One user message containing both worked examples followed by the query. |
| `multi_turn_chat` | Two user/assistant pairs followed by the final user query. |

Set `prompt.instruction` to your own text or set `add_instruction: false` under `prompt` to omit it. Zero-shot requests pass through the query without an added instruction.

## Evaluation

Run the [text recipe](recipes/text.yaml), then compare 0-shot and 2-shot [image QA](recipes/eval.yaml) across two seeds. `replay` uses the same examples with a different backend or strategy. `rescore` uses the saved predictions. [Diagnosis](recipes/diagnose.yaml) changes the demonstrations and compares the results query by query.

```bash
icl run recipes/text.yaml -o "$PWD/runs/text"
icl run recipes/eval.yaml --shots 0 2 --seeds 42 43 -o "$PWD/runs/eval"
icl replay runs/eval/k2_seed42 --backend mock --strategy copy_last_demo --scorer vqa -o "$PWD/runs/replay"
icl rescore runs/eval/k2_seed42 --scorer exact_match
icl diagnose recipes/diagnose.yaml -o "$PWD/runs/diagnosis"
```

Start with `runs/eval/sweep_summary.json`. Check **coverage** and **judge_status** before comparing scores. The sample mock has no answer to copy at zero shots, so those runs report `partial`. With ten entries in `acceptable_answers`, `vqa` averages agreement over the [ten leave-one-out panels](https://visualqa.org/evaluation.html). Keep repeated votes. Three matches give 0.9. Other lengths use normalized alias matching. Compare `mean_score` for partial credit and `accuracy` for the fraction receiving full credit. Use the benchmark evaluator for official normalization and metrics.

`icl run` resolves relative output paths from the working directory. Explicit `--k` and `--seed` replace the corresponding YAML sweep axes. Use either the singular or plural flag for each axis. A dry run against a populated run directory writes under `.previews/`. Keep a named UI plan such as `trial.json` with its `trial.json.labels.json` file when moving it. Ordinary run directories keep `labels.json`.

| File in a single run | Use it to |
|---|---|
| `plan.json` | Inspect frozen episodes or replay them on a different backend. |
| `predictions.jsonl` and `labels.json` | Inspect outputs and separate references, or rescore without inference. |
| `eval_report.json` | Review per-query scores, failures, and uncertain requests when labels were supplied. |
| `run_manifest.json` | Check the model, inference fingerprint, configuration, and coverage. |

Use `--dry-run` to preview requests without inference. Use `--trace-mode sample` for occasional render details or `off` to disable traces. Each run directory should have one writer.

## Interpretability

**Which example changes the answer?** `icl explain` freezes the selected examples and runs paired interventions against the same queries. Try the bundled offline model first.

```bash
icl explain recipes/diagnose.yaml --dry-run
icl explain recipes/diagnose.yaml --max-requests 30 --thumbnails -o runs/explain
```

Open `runs/explain/explanation.html` locally. Select **Remove example · #1**, then **#2**. The mock copies the first answer. Removing the first example lowers the mean score by 1.00, while removing the second leaves it unchanged. Select a query to inspect the original examples and both predictions. Read `explanation.json` for the per-query data.

- `leave_one_out` removes one demonstration at a time. `remove_image` or `remove_text` removes just that input modality at one position and keeps the answer. Positions start at 1. The query stays intact.
- `reverse_order` reverses the examples. `swap_images` and `swap_answers` rotate images or answers among the selected examples. Image rotation needs at least two image-bearing examples with equal image counts. Add `zero_shot` explicitly to compare against the bare query.
- **Score drop** is the baseline score minus the edited score on paired, scored queries. **Flip rate** compares trimmed predictions on successful pairs, including unlabeled queries. An unchanged input, empty remaining input or failed request contributes no pair. Missing scores appear as a dash. Removing the last example also removes the ICL instruction.
- Use `--limit 10` and `--probes leave_one_out swap_images` to narrow a run. `--dry-run` counts planned predictions before cache reuse. `--max-requests` checks that count before inference. Transport retries and separate judge calls can cost extra. Omit `--thumbnails` to exclude local image previews. Results still contain prompts and predictions, so review them before sharing.

```python
from icltoolkit import Session
from icltoolkit.services.session import load_queries_from_config

session, cfg = Session.from_config("recipes/diagnose.yaml")
queries, labels = load_queries_from_config(cfg)
plan = session.plan(queries, k=2, seed=42)
report = session.explain(
    plan, labels=labels, probes=["leave_one_out", "remove_image"],
    max_requests=15, output_dir="runs/positions",
)
for group in report["interventions"]:
    print(group["key"], group["paired"], group["mean_score_drop"])
```

### Attention by token span

For a model that exposes attention, pass post-softmax probabilities shaped `[..., query_tokens, key_tokens]`. Map the processor's **expanded** image and text tokens to disjoint, zero-based, half-open ranges. The example uses synthetic weights. The last query row is selected by default. Pass `query_rows=[...]` to average specific rows. Layer and head axes are preserved, with unassigned mass under `other`.

```python
import numpy as np
from icltoolkit import attention_by_span

weights = np.array([[[0.1, 0.2, 0.4, 0.1, 0.2]]])
mass = attention_by_span(weights, {"demo_image": (0, 2), "demo_answer": (2, 3)})
print(mass["demo_image"], mass["demo_answer"], mass["other"])
```

An attention total describes how probability is distributed. Compare it with the intervention results and account for different span lengths, positional shifts and generation variability before drawing conclusions about a mechanism.

## Model APIs

For a hosted or local OpenAI-compatible Chat Completions endpoint, set `ICL_BASE_URL`, `ICL_MODEL`, and `OPENAI_API_KEY` in your environment. Copy `shapes.yaml` to `api.yaml` and replace its `backend` block.

```yaml
backend:
  type: openai_compat
  base_url: "${ICL_BASE_URL}"
  model: "${ICL_MODEL}"
  api_key_env: OPENAI_API_KEY
  temperature: 0
  max_tokens: 128
  concurrency: 2
```

```bash
icl run api.yaml --dry-run -o "$PWD/runs/api"
```

Inspect `runs/api/dry_run_preview.json` and confirm that the model accepts multiple images. Remove `--dry-run` to send the query and selected demonstrations to the endpoint. Requests may incur charges.

### Resume a run

Rerun the inference command with the same output directory. The toolkit checks the model, generation settings, and rendered request before reusing predictions. Keep the hidden `.requests/` directory with the results. Treat checkpoints, traces, and reference labels as private data.

A timeout can leave a request in `uncertain_timeout` even if the provider completed it. Check the provider's request history before using `--retry-uncertain` or `retry_uncertain=True`.

## VLMEvalKit

Run `python -m pip install ".[vlmeval]"` for table support and install [VLMEvalKit](https://github.com/open-compass/VLMEvalKit/tree/3af744d122d4fff02dbd3edd663b34ca78957e7a) separately. The CLI lists models and datasets registered in your local installation.

```bash
icl vlmeval status
icl vlmeval list-models
icl vlmeval list-datasets
```

Use `VLMEvalKitAdapterRunner.run` in Python for evaluation. The adapter binds each episode to a dataset and native index, injects demonstrations into the native prompt once, and checks coverage before scoring or submission.

<details>
<summary>Preview a single-turn image QA dataset with an existing model</summary>

The example expects a dataset with `index` and `question` columns, a `dump_image` method, and an ICLToolKit pipeline configured with a suitable demonstration bank.

```python
from icltoolkit.integrations.vlmevalkit import VLMEvalKitAdapterRunner

def preview_vqa(dataset, model, model_name, pipeline):
    episodes = [
        pipeline.prepare(
            query_id=str(row["index"]),
            dataset_name=dataset.dataset_name,
            native_index=row["index"],
            image=dataset.dump_image(row),
            question=row["question"],
            k=2,
        )
        for _, row in dataset.data.iterrows()
    ]
    return VLMEvalKitAdapterRunner().run(
        dataset=dataset, model=model, model_name=model_name,
        episodes=episodes, work_dir="runs/native", dry_run=True,
    )
```

Pass an upstream model or `OpenAICompatBackend`. Set `dry_run=False` after checking the previews to run inference and evaluation.

</details>

The default path supports synchronous, single-turn image and text tasks. Video, native multi-turn tasks, and the dedicated async pipeline require separately verified combinations. Registry discovery alone does not establish compatibility.

## SFT export

```bash
icl generate recipes/sft.yaml --validate -o "$PWD/runs/sft"
```

The [SFT recipe](recipes/sft.yaml) draws targets from `train_pool`, demonstrations from `bank`, and held-out examples from `queries`. Its `training.mixture` combines original answers (`regular`), consistent label permutations (`label_remap`), and synthetic answer transformations (`rule_induction`).

The command writes `sft_train.jsonl`, `sft_sharegpt.json`, `dataset_info.json` for LLaMA-Factory, and `sft_manifest.json`. Validation reads the files back. Training runs separately.

The default `query_only` supervises the final answer. To supervise every answer, pair `multi_turn_chat` with `all_answers`. For multi-turn data with only the final answer supervised, use JSONL. When using the Python API, pass the held-out samples as `eval_queries` to `session.export` so the toolkit can detect shared images and documents.

## Agentic ICL

**Can a model change its examples after a first attempt?** In the [offline recipe](recipes/agentic.yaml), the three questions have identical text. Text retrieval puts the red circle first for all three. The mock model copies that answer. For the blue square and green triangle, a color check asks for another attempt with image and text retrieval.

```bash
icl agent recipes/agentic.yaml --dry-run
icl agent recipes/agentic.yaml --max-requests 6 -o runs/agentic
icl view runs/agentic
```

The preview gives an upper bound of six model calls. This run uses five, with no API key or model download. Open the second row of `runs/agentic/trajectories.jsonl` to see the change from `red circle` to `blue square`. The `visual_match` check compares color histograms and is specific to these shapes. For other tasks use `format`, `none` or your own feedback function. Reference answers enter only at final scoring.

```python
from icltoolkit import AgenticICLEnv, ContentPart, Query
from icltoolkit.sample_data import get_sample_path

env = AgenticICLEnv.from_config("recipes/agentic.yaml")
query = Query(
    id="example",
    task_type="vqa",
    parts=(
        ContentPart.from_image(get_sample_path("images/blue_square_q.png")),
        ContentPart.from_text("What color and shape are shown in the image?"),
    ),
)
result = env.run(query)
for step in result.trajectory.steps:
    if step["action"] == "predict":
        print(step["after"], step["prediction"])
```

### Control the policy

- Call `env.run(query, agent=policy)` with an object implementing `act(observation)`. For manual control, call `env.reset(query)` and then `env.step(action)`. Each step returns `(observation, 0.0, terminated, truncated, info)`. The environment supports inference and supplies no training reward.
- Choose from `observation.available_actions`. Use `observation.candidate_scores` for retrieval scores and `observation.attempts` for earlier answers and feedback. For example, `"retrieve_text"` creates a candidate pool and `{"name": "select", "demo_ids": ["mm_d2", "mm_d1"]}` specifies the order. A new retrieval clears the selection. Use `filter` and `rerank` on candidates, or `add_demo`, `remove_demo`, `replace_demo` and `reorder` on selected examples. Changing the context invalidates the previous prediction. Then use `predict`, optionally `request_feedback`, and `stop`.
- `retrievers` maps actions to selector settings. The rule policy tries them in YAML order. For text-only runs use `retrieve_text` or `retrieve_diverse`. The sample also configures `retrieve_multimodal`, `retrieve_image` and `retrieve_mmices` with an offline encoder.
- `env.evaluate(queries, labels=labels, run_dir="runs/adaptive")` saves the final plan and predictions alongside trajectories. Inspect `coverage`, `truncated` and `terminations`. A budget limit keeps only a prediction that still matches the current selection. `icl replay` uses the final plan. Run `icl agent` again to repeat planning.

### Use a planning model

Copy the recipe, raise `environment.max_model_calls` to `12` and replace its `agent` and `feedback` sections with the following settings. Follow [Model APIs](#model-apis) for environment variables. The top-level `backend` still answers the question. Configure it separately to replace the mock.

```yaml
agent:
  type: mllm_planner
  backend:
    type: openai_compat
    base_url: "${ICL_BASE_URL}"
    model: "${ICL_MODEL}"
    api_key_env: OPENAI_API_KEY
    temperature: 0
feedback:
  type: format
```

`llm_planner` sends text and candidate answers. `mllm_planner` also sends the query and candidate images. For model feedback, set `feedback.type` to `model`, add a separate `feedback.backend` and set `feedback.include_images` explicitly. The feedback model sees the selected examples and prediction. Check data permissions and cost before using a remote endpoint. Use `--limit 1 --dry-run` to preview the budget.

`environment.max_steps` limits actions per query. `max_model_calls` counts planning, model feedback and prediction, including checkpoint hits. Optional `environment.max_tokens` bounds cumulative estimated input tokens. `--max-requests` checks the batch upper bound before inference. Transport retries and generated tokens can affect billing. Check uncertain timeouts before using `--retry-uncertain`.

## Development

These commands apply only to a development copy containing `tests/`. The public source snapshot and installable packages omit that directory.

```bash
python -m pip install -e ".[dev,vlmeval]"
python -m pytest tests
```

[Apache License 2.0](LICENSE)
