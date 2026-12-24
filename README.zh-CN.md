# ICLToolKit

[English](README.md) · **简体中文**

**面向多模态与纯文本上下文学习的 Python 工具箱。**

上下文学习（In-Context Learning，ICL）让模型先看几条带答案的示例（demonstrations），再回答新问题。同一道题，换一条示例、调换两张图片的顺序，或改用多轮对话，都可能改变模型的回答。

ICLToolKit 把待回答的问题、按顺序排列的示例和提示词配置保存为一个 **Episode**。你可以查看渲染后的提示词，只改动其中一条示例，或让不同模型参考同一组示例作答。构造监督微调（SFT）数据时，也可以复用这套示例库。

[快速上手](#快速上手) · [模块介绍](#模块介绍) · [使用自己的数据](#使用自己的数据) · [评测与重放](#评测与重放) · [可解释性分析](#可解释性分析) · [模型 API](#模型-api) · [VLMEvalKit](#vlmevalkit) · [导出 SFT 数据](#导出-sft-数据)

## 快速上手

需要 Python 3.10 或更高版本。以下命令以 macOS 或 Linux 为例，请在仓库根目录或源码发行包解压后的根目录执行。安装完成后，内置示例可以在 CPU 上离线运行，无需下载模型权重或配置 API 密钥。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
icl demo
```

### 交换两条示例，观察答案变化

浏览器会打开[本地检查界面](http://localhost:8765)。第一道题问的是**图中物体是什么颜色、什么形状？** 模型会按以下顺序看到两条示例和待回答的问题。

| 示例 1 | 示例 2 | 待回答的问题 |
|:---:|:---:|:---:|
| ![红色圆形](src/icltoolkit/sample_data/images/red_circle.png) | ![黄色菱形](src/icltoolkit/sample_data/images/yellow_diamond.png) | ![另一张红色圆形图片](src/icltoolkit/sample_data/images/red_circle_q.png) |
| `red circle` | `yellow diamond` | **?** |

1. 点击 **Run Predict**。离线模拟后端会复制第一条示例的答案，因此得到 `red circle`。
2. 点击 **↑**，将黄色菱形移到第一位。在提示词预览中确认图片顺序已变化。上一次预测会被标记为已失效。
3. 再次点击 **Run Predict**，答案变为 `yellow diamond`。点击 **Save Version** 可以保存这次调整。

固定规则让顺序变化的影响一目了然。评估视觉推理能力时，请换用真实的视觉模型。体验结束后，在终端按 **Ctrl+C** 停止服务。

### 跑一次纯文本任务

```bash
icl run recipes/offline.yaml -o "$PWD/runs/offline"
icl view runs/offline
```

[这份 2-shot 配方](recipes/offline.yaml)用两条客服请求做意图分类。两道题看到的第一条示例相同，模拟后端在两题中**答对 1 题**（`accuracy: 0.5`，`coverage: 1.0`）。`icl view` 在 8766 端口打开已保存的结果。想直接编辑内置文本示例，可以运行 `icl demo --text`。

## 模块介绍

| 任务 | 入口 | 可以做什么 |
|---|---|---|
| 构建示例库 | `DemoBank` · [数据模块](src/icltoolkit/data/) | 混合多个数据集，筛选划分和子集，分配各来源数量，排除共享资源。 |
| 检索示例 | [编码器](src/icltoolkit/encoders/) · [选择器](src/icltoolkit/retrieval/) | 选择嵌入模型、检索策略、多样性和示例展示顺序。 |
| 检查单道题 | `ICLPipeline` · [提示词](src/icltoolkit/prompts/) · [可视化界面](src/icltoolkit/ui/) | 预览消息、替换示例、核对图片顺序、保存修改。 |
| 批量评测 | `Session` · [评测模块](src/icltoolkit/evaluation/) | 比较不同示例数和随机种子，断点续跑，重放计划或重新评分。 |
| 接入模型 | [推理后端](src/icltoolkit/backends/) · [VLMEvalKit 适配器](src/icltoolkit/integrations/vlmevalkit/) | 使用离线模拟后端、兼容 API 或基准测试的原生模型。 |
| 诊断模型行为 | [诊断模块](src/icltoolkit/diagnosis/) | 逐题分析示例位置、模态和图文配对对结果的影响，按 token 区间统计开放模型的注意力。 |
| 准备训练数据 | [SFT 生成器](src/icltoolkit/training/) | 混合多种数据构造策略，选择参与监督的回答，校验导出文件。 |

### 用 Python 复现图文示例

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

`prepare` 选择示例，`preview` 在本地生成提示词，`predict` 直接使用已选示例推理。批量运行时，用 `plan = session.plan(queries, k=2, seed=42)` 固定选例，再调用 `session.evaluate(plan, labels=labels)`。直接传入文本、图片或图文交错片段的写法见 [Python 入门示例](examples/quickstart.py)。

## 使用自己的数据

在项目根目录创建 `shapes.jsonl`，每行写入一条记录。下面先引用内置图片，跑通后即可换成自己的文件。

```jsonl
{"id":"blue-1","split":"train","image":"sample://images/blue_square.png","question":"What shape is this?","answer":"square"}
{"id":"red-1","split":"train","image":"sample://images/red_circle.png","question":"What shape is this?","answer":"circle"}
{"id":"blue-2","split":"eval","image":"sample://images/blue_square_q.png","question":"What shape is this?","answer":"square"}
```

在同一目录创建 `shapes.yaml`。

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

针对 `blue-2`，图像选择器会找出 `blue-1`，模拟后端返回 `square`。换用自己的数据时，请注意以下三点。

- **输入格式**　纯文本用 `text`，单图用 `image`，多图用 `images`，需要指定图文交错顺序时用 `parts`。图片相对路径以 JSONL 文件所在目录为起点。示例需要 `answer`。评测题的答案可省略，提供时会单独保存用于评分。
- **数据隔离**　评测题的 ID 必须唯一。若不同来源或划分的示例 ID 重名，示例库会把冲突项改为 `source::split::id`，保留原始 ID 用于排除检查。同一文档的不同页面或裁剪图可共用 `group_id`。工具还会逐张检查本地图片内容。远程图片请使用稳定的 URL 或显式图片 ID。
- **多源混合**　在 `bank.sources` 中按 `split`、`subset` 或 `ids` 筛选。单源 `bank.path` 支持同样的筛选和采样选项。每个来源可选 `count`、`fraction`、`ratio` 中的一种分配方式。使用比例时需要指定 `total_size`。[混合建库配方](recipes/bank.yaml)先从 12 个名额中固定分配 2 个，再按 7:3 分配剩余的 10 个。

```bash
icl bank build recipes/bank.yaml -o "$PWD/runs/bank"
```

建库目录包含 `bank.jsonl` 和 `manifest.json`。在根目录的配方里设置 `bank: {load_path: runs/bank}` 即可复用这份示例库。

### 选择策略与提示词格式

| 选例目标 | `selector.type` |
|---|---|
| 随机抽样、固定示例或手动指定 | `random`、`fixed`、`manual` |
| 按文本、图像或两者的加权得分排序 | `text_sim`、`image_sim`、`weighted_fusion` |
| 先按图像相似度召回，再按问题相似度排序 | `mmices` |
| 用最大边际相关性（MMR）减少重复示例 | `diversity` |
| 为每道题分配来自不同数据源的示例数量 | `quota` |

筛选后候选不足时，可以在计划中查看实际示例数 `actual_k` 和缺少的数量 `shortfall`。接入自己的排序方法可参考[自定义选择器示例](examples/custom_selector_plugin.py)。

每道题的配额总和必须等于请求的示例数。要使用 TF-IDF，可设置 `selector: {type: text_sim, text_encoder: tfidf, cache_dir: .icltoolkit_cache}`。拟合只使用筛选后允许参与检索的示例文本。缓存会按语料分别保存词表和 IDF 权重。

离线配方使用 `histogram` 和 `hash`。视觉选择器未指定图像编码器时，默认使用 `openai/clip-vit-large-patch14`。运行 `python -m pip install ".[vision]"` 安装 CLIP 相关依赖。Sentence Transformers 和 FAISS 对应的安装选项分别是 `.[text]` 和 `.[faiss]`。首次调用预训练模型时可能需要下载权重。

| `prompt.format` | 两条示例如何传给模型 |
|---|---|
| `single_turn_interleaved`（默认） | 把两条带答案的示例和待回答的问题按顺序放进一条用户消息。 |
| `multi_turn_chat` | 先发送两组用户提问和助手回答，再发送最后一条用户提问。 |

可以用 `prompt.instruction` 自定义指令，或在 `prompt` 下设置 `add_instruction: false` 关闭指令。0-shot 只传入原始问题，不额外添加指令。

## 评测与重放

先运行[文本配方](recipes/text.yaml)，再用两个随机种子比较[图像问答](recipes/eval.yaml)的 0-shot 和 2-shot 结果。`replay` 保留原来的选例，更换后端或推理策略。`rescore` 直接使用已保存的预测重新评分。[诊断配方](recipes/diagnose.yaml)则会改动示例，逐题比较变化。

```bash
icl run recipes/text.yaml -o "$PWD/runs/text"
icl run recipes/eval.yaml --shots 0 2 --seeds 42 43 -o "$PWD/runs/eval"
icl replay runs/eval/k2_seed42 --backend mock --strategy copy_last_demo --scorer vqa -o "$PWD/runs/replay"
icl rescore runs/eval/k2_seed42 --scorer exact_match
icl diagnose recipes/diagnose.yaml -o "$PWD/runs/diagnosis"
```

打开 `runs/eval/sweep_summary.json`，比较分数前先看覆盖率 **coverage** 和评分状态 **judge_status**。内置模拟后端在 0-shot 时没有可复制的答案，因此这两组会显示 `partial`。当 `acceptable_answers` 包含 10 票时，`vqa` 对[十组留一评分](https://visualqa.org/evaluation.html)求平均。请保留重复的标注，命中 3 票得 0.9 分。其他长度按归一化后的可接受答案匹配。看软分用 `mean_score`，看获得满分的样本比例用 `accuracy`。正式结果请使用基准原生的归一化和评测流程。

`icl run` 的相对输出路径以当前工作目录为起点。显式传入的 `--k` 和 `--seed` 分别覆盖 YAML 中相应的扫描列表。同一参数的单数和复数形式不能同时指定。在已有运行目录中预览时，输出会写入 `.previews/`。移动界面另存的计划时，请将 `trial.json` 和对应的 `trial.json.labels.json` 一起移动。普通运行目录仍然使用 `labels.json`。

| 单次运行的文件 | 用途 |
|---|---|
| `plan.json` | 检查每道题的选例和顺序，或换后端重放。 |
| `predictions.jsonl` 与 `labels.json` | 分别查看模型输出和参考答案，无需再次推理即可重新评分。 |
| `eval_report.json` | 提供参考答案时，查看逐题得分、失败项和状态未知的请求。 |
| `run_manifest.json` | 核对模型、推理指纹、配置和覆盖率。 |

用 `--dry-run` 在推理前预览请求。设置 `--trace-mode sample` 可抽样记录渲染细节，设为 `off` 可关闭跟踪。每个运行目录同一时间只用一个进程写入。

## 可解释性分析

**哪一条示例改变了答案？** 从 0.1.2 开始，`icl explain` 会固定已选示例，在相同问题上做配对干预。可以先用内置的离线模拟模型体验。

```bash
icl explain recipes/diagnose.yaml --dry-run
icl explain recipes/diagnose.yaml --max-requests 30 --thumbnails -o runs/explain
```

本地打开 `runs/explain/explanation.html`，依次选择 **Remove example · #1** 和 **#2**。模拟模型会复制第一条示例的答案。去掉第一条后平均分下降 1.00，去掉第二条后分数不变。选择题目可以核对原始示例和干预前后的预测。逐题数据保存在 `explanation.json`。

- `leave_one_out` 逐条移除示例。`remove_image` 和 `remove_text` 分别移除指定示例的输入图片或文字，保留答案。位置从 1 开始计数，查询内容保持不变。
- `reverse_order` 反转顺序。`swap_images` 和 `swap_answers` 在选中的示例之间循环交换图片或答案。交换图片需要至少两条含图示例，且各条的图片数量相等。可以显式选择 `zero_shot`，对照只保留查询的结果。
- **分数下降量**等于基线分减去干预后得分，只统计两边都成功评分的题目。**预测变化率**比较两次成功预测去掉首尾空白后的文本，无标签时也能计算。输入无变化、移除后示例输入为空、请求失败时不计入有效配对。缺失分数显示为短横线。移除最后一条示例也会移除 ICL 指令。
- 用 `--limit 10` 和 `--probes leave_one_out swap_images` 缩小实验规模。`--dry-run` 预估缓存复用前的预测次数，`--max-requests` 在推理前检查该上限。网络重试和独立裁判调用可能另行计费。默认不嵌入本地图片，使用 `--thumbnails` 可添加缩略图。实验产物仍包含提示词和预测，分享前请检查内容。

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

### 按 token 区间分析注意力

若模型能导出注意力，请传入形状为 `[..., query_tokens, key_tokens]` 的 softmax 后概率。根据处理器**展开图像后的实际 token 序列**划分互不重叠、从 0 开始的左闭右开区间。下面使用合成权重。默认取最后一个查询位置，也可用 `query_rows=[...]` 指定多个位置取平均。输出保留层和注意力头维度，未分配的概率归入 `other`。

```python
import numpy as np
from icltoolkit import attention_by_span

weights = np.array([[[0.1, 0.2, 0.4, 0.1, 0.2]]])
mass = attention_by_span(weights, {"demo_image": (0, 2), "demo_answer": (2, 3)})
print(mass["demo_image"], mass["demo_answer"], mass["other"])
```

注意力总量描述概率如何分布。分析机制时，建议对照输入干预的结果，并考虑区间长度、位置移动和生成随机性。

## 模型 API

如果使用兼容 OpenAI Chat Completions 的云端或本地服务，请先在环境中设置 `ICL_BASE_URL`、`ICL_MODEL` 和 `OPENAI_API_KEY`。将 `shapes.yaml` 复制为 `api.yaml`，替换其中的 `backend` 配置。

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

查看 `runs/api/dry_run_preview.json`，确认模型支持多图输入。去掉 `--dry-run` 后，工具会把问题和已选示例发送给服务端，可能产生费用。

### 断点续跑

在同一输出目录重新执行推理命令即可续跑。工具会在复用预测前核对模型、生成参数和渲染后的实际请求。移动结果时，请保留隐藏目录 `.requests/`。检查点、渲染跟踪和参考答案可能包含私有数据，请妥善保管。

状态为 `uncertain_timeout` 的请求可能已在服务端执行。请先核对服务端记录，再决定是否通过命令行 `--retry-uncertain` 或 Python 参数 `retry_uncertain=True` 补发。

## VLMEvalKit

运行 `python -m pip install ".[vlmeval]"` 安装表格处理依赖，另行安装 [VLMEvalKit](https://github.com/open-compass/VLMEvalKit/tree/3af744d122d4fff02dbd3edd663b34ca78957e7a)。以下命令可查看本地安装版本已注册的模型和数据集。

```bash
icl vlmeval status
icl vlmeval list-models
icl vlmeval list-datasets
```

实际评测通过 Python 调用 `VLMEvalKitAdapterRunner.run`。适配器按数据集名称和原生索引绑定每个 Episode，在原生提示词中插入一次示例，并在评分或导出提交文件前检查结果完整性。

<details>
<summary>使用已有模型预览单轮图像问答数据集</summary>

下面假设数据集包含 `index` 和 `question` 两列，提供 `dump_image` 方法，并且已为 ICLToolKit 的 `pipeline` 配置合适的示例库。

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

可以传入上游模型实例或 `OpenAICompatBackend`。确认预览后，将 `dry_run` 改为 `False` 即可执行推理和评测。

</details>

默认支持同步、单轮的图像和文本任务。视频、原生多轮任务和专用异步流程需要单独验证模型与数据集的组合。能列出某个模型或数据集，不代表相应组合已经通过验证。

## 导出 SFT 数据

```bash
icl generate recipes/sft.yaml --validate -o "$PWD/runs/sft"
```

[SFT 配方](recipes/sft.yaml)从 `train_pool` 选取训练目标，从 `bank` 选取示例，用 `queries` 指定需要隔离的评测样本。`training.mixture` 可以按比例混合三种策略，分别是保留原答案（`regular`）、对示例与目标统一重映射标签（`label_remap`）和按同一合成规则变换答案（`rule_induction`）。

命令会生成 `sft_train.jsonl`、`sft_sharegpt.json`、供 LLaMA-Factory 使用的 `dataset_info.json` 和 `sft_manifest.json`。`--validate` 会读回并校验导出的文件。模型训练需另行启动。

默认的 `query_only` 只监督最终回答。要监督所有回答，请将 `multi_turn_chat` 与 `all_answers` 配合使用。多轮对话只监督最终回答时，请使用 JSONL。通过 Python 导出时，将完整的评测样本传给 `session.export` 的 `eval_queries` 参数，以便检查共享图片和文档。

## 开发与测试

以下命令仅适用于包含 `tests/` 的开发副本。公开源码和安装包均不含测试目录。

```bash
python -m pip install -e ".[dev,vlmeval]"
python -m pytest tests
```

[Apache License 2.0](LICENSE)
