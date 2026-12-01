# Are Image Generators Zero-Shot Perceivers? A Rigorous Evaluation

[*Shangzhe Di*](https://dszdsz.cn/), [*Zhaokai Wang*](https://www.wzk.plus/), [*Weidi Xie*](https://weidixie.github.io/)

**ProbeGen** poses depth estimation, referring/reasoning segmentation and object
counting as text-prompted image generation, and scores the generated images on
11 public benchmarks. This repository provides the benchmark data and the code
to generate and evaluate predictions with the paper's default settings.


| Task                   | Benchmarks                   | Metrics    |
| ---------------------- | ---------------------------- | ---------- |
| Monocular depth        | NYUv2, DIODE, ScanNet, KITTI | AbsRel     |
| Referring segmentation | RefCOCO, RefCOCO+, RefCOCOg  | gIoU, cIoU |
| Reasoning segmentation | ReasonSeg                    | gIoU, cIoU |
| OOD segmentation       | DRAM, Manga109               | gIoU, cIoU |
| Counting               | PixMo-Points                 | MAE, RMSE  |


## Setup

```bash
git clone https://github.com/Becomebright/ProbeGen.git && cd ProbeGen
pip install -e .
# For local open-weight generators and depth/segmentation specialists:
pip install -e ".[local]"
```

Download the data into `data/` as described in [DATA.md](DATA.md).

## Generate

For hosted API models, copy the API template and add your key (`api.local.yaml`
is git-ignored):

```bash
cp api.sample.yaml api.local.yaml
python -m probegen_eval generate --dataset ReasonSeg --model nano-banana-2
```

For local open-weight generators (no API key required; weights are loaded from
Hugging Face by default or from `--model-path`):

```bash
python -m probegen_eval generate --dataset ReasonSeg --model flux-2-dev
python -m probegen_eval generate --dataset ReasonSeg --model qwen-image-edit-2511 \
  --model-path /path/to/Qwen-Image-Edit-2511
```

Pass `--cpu-offload` to enable diffusers model CPU offloading on smaller GPUs
(e.g. 24 GB VRAM), and `--device` to select the torch device (default `cuda`).
Run `python -m probegen_eval list-models` to see all registered models, or see
[ADDING_MODELS.md](ADDING_MODELS.md) to add your own model (zero-code via
`--model vllm-omni` or via a 15-line `--model-module` plugin).


| `--model`                  | Model ID                                    | Backend / API (`api.local.yaml` section)                                                       |
| -------------------------- | ------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `nano-banana-2`            | `gemini-3.1-flash-image-preview`            | Gemini (`gemini`)                                                                              |
| `nano-banana-pro`          | `gemini-3-pro-image-preview`                | Gemini (`gemini`)                                                                              |
| `nano-banana-2.1`          | `gemini-nano-banana-2.1`                    | Gemini (`gemini`)                                                                              |
| `gpt-image-2`              | `gpt-image-2`                               | OpenAI image edits (`openai`)                                                                  |
| `seedream-5.0`             | `doubao-seedream-5-0-260128`                | Volcengine Ark image generation (`seedream`)                                                   |
| `flux-2-dev`               | `diffusers/FLUX.2-dev-bnb-4bit`             | Local GPU (`diffusers`, NF4 4-bit)                                                             |
| `qwen-image-edit-2511`     | `Qwen/Qwen-Image-Edit-2511`                 | Local GPU (`diffusers`, bfloat16)                                                              |
| `qwen-image-2.1`           | `Qwen/Qwen-Image-2.1`                       | Local GPU (40 steps; `diffusers` `QwenImage21Pipeline` or vLLM-Omni via `--vllm-url`)          |
| `qwen-image-2.1-turbo`     | `Qwen/Qwen-Image-2.1-Turbo`                 | Local GPU (8-step checkpoint; `diffusers` `QwenImage21Pipeline` or vLLM-Omni via `--vllm-url`) |
| `vllm-omni`                | User-specified (`--vllm-model`)             | Any image-editing model served via vLLM-Omni / SGLang (`/v1/images/edits`)                     |
| `depth-anything-v2`        | `depth-anything/Depth-Anything-V2-Large-hf` | Specialist, depth only                                                                         |
| `marigold`                 | `prs-eth/marigold-depth-v1-1`               | Specialist, depth only (16-bit PNG; evaluate with `--alignment least_square`)                  |
| `lotus-2`                  | `haodongli/Lotus-2` + `FLUX.1-dev`          | Specialist, depth only (16-bit PNG; pass `--repo-dir` and `--base-model-path`)                 |
| `sam3-qwen3-vl-8b` / `32b` | SAM3 + `Qwen3-VL-{8B,32B}-Thinking`         | Specialist, segmentation only (patched SAM3 fork + vLLM server)                                |
| `samtok`                   | `zhouyik/Qwen3-VL-8B-SAMTok`                | Specialist, segmentation only (pass `--repo-dir` and `--model-path`)                           |
| `countgd++`                | CountGD++                                   | Specialist, counting only (outputs `.txt`; pass `--repo-dir`)                                  |
| `gemini-3.5-flash`         | `gemini-3.5-flash`                          | Gemini (`gemini`), counting only                                                               |
| `gpt-5.4`                  | `gpt-5.4`                                   | OpenAI chat completions (`openai`), counting only                                              |
| `claude-opus-4.7`          | `claude-opus-4-7`                           | Anthropic messages (`anthropic`), counting only                                                |


Specialist model notes:

- **Depth Anything V2 / Marigold / Lotus-2:** `depth-anything-v2` loads from Hugging Face by default (or a `.pth` checkpoint via `--model-path` + `--repo-dir`). `marigold` and `lotus-2` save 16-bit PNGs; evaluate Marigold with `--alignment least_square`. `lotus-2` requires a checkout of [Lotus-2](https://github.com/EnVision-Research/Lotus-2) via `--repo-dir` and `FLUX.1-dev` via `--base-model-path`.
- **SAM3 + Qwen3-VL-Thinking:** install the patched SAM3 fork (`https://github.com/Becomebright/sam3`), start a vLLM server (`--vllm-url`, `--vllm-model`), and pass the SAM3 checkpoint via `--model-path`.
- **Qwen3-VL-SAMTok:** pass the SAMTok code directory (`model.py`, `point_sample.py`) via `--repo-dir` and the model directory (`Qwen3-VL-8B-SAMTok` with `sam2.1_hiera_large.pt` and `mask_tokenizer_256x2.pth`) via `--model-path`.
- **CountGD++:** clone [CountGDPlusPlus](https://github.com/niki-amini-naieni/CountGDPlusPlus), download `checkpoints/countgd_plusplus.pth` and `checkpoints/bert-base-uncased`, and pass `--repo-dir` (plus optional `--conf-thresh` and `--num-pseudo-exemplars`). Works with `pip install -e ".[local]"` (uses a pure-PyTorch GPU fallback if the GroundingDINO CUDA op is not compiled) or in CountGD++'s own environment via `pip install -e . --no-deps`.

The last three models in the table are MLLMs: on PixMo-Points they (and `countgd++`) answer with a number (saved as
`.txt`) instead of an image. Predictions are saved to `outputs/<model>/<dataset>/`. Rerunning the command
skips existing predictions and retries failed ones. Use `--n-samples 5` for a
quick test.

Default settings from the paper: the input (with its EXIF orientation applied) is resized to a 1024-pixel long side
and sent as JPEG together with the task prompt (mid version, below).


| Task                   | Prompt                                                                                                                                                                                |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Referring segmentation | `Segment {label}. Make the target object pure white and everything else pure black.`                                                                                                  |
| Reasoning segmentation | `{question}` + `Create a binary segmentation mask for the target object that satisfies the above description. Make the target object pure white and everything else pure black.`      |
| OOD segmentation       | `Segment all {label}. Make the target objects (one or more) pure white and everything else pure black.`                                                                               |
| Depth                  | `Create a grayscale depth map of this image: brighter = closer, darker = farther.`                                                                                                    |
| Counting               | `Put one small solid red dot precisely on each {label} in this image. Use the same bright red color for every dot. Do not change anything else in the image.`                         |
| Counting (MLLMs)       | `Count all objects of {label} in the image. Answer with a single integer only. Do not include words, punctuation, reasoning steps, or explanations. If uncertain, guess one integer.` |


## Evaluate

```bash
python -m probegen_eval evaluate --dataset ReasonSeg \
  --predictions outputs/nano-banana-2/ReasonSeg --output reports/reasonseg.json
```

Predictions from other models can be evaluated in the same way: save one image
per sample in a folder, named by the `prediction` field of
`manifests/<dataset>.json`. Missing predictions are excluded from the metrics
and listed in the report.

- **Segmentation:** the prediction is converted to grayscale, resized to the
ground-truth resolution and binarized with Otsu's threshold. gIoU is the mean
per-image IoU, cIoU the cumulative intersection over cumulative union.
ReasonSeg "ignore" regions are excluded from both, as in LISA.
- **Depth:** the grayscale prediction (8-bit or 16-bit PNG; brighter = closer)
is aligned to the ground truth by least-squares scale and shift in disparity
space (`--alignment least_square_disparity`, default) or depth space
(`--alignment least_square`, used for Marigold). KITTI predictions are resized
to the full frame and given the same benchmark crop as the ground truth; DIODE
pixels outside 0.6-350 m are not scored.
- **Counting:** red dots added relative to the input are detected by color,
difference and shape filtering, and counted. For MLLM answers (`.txt`), the
first integer in the text is the count (0 if there is none).

Metrics are reported as fractions; multiply by 100 for the paper's tables.

## Visualize

```bash
python -m probegen_eval visualize --model nano-banana-2
```

This writes `reports/nano-banana-2/index.html`, a single self-contained page
(thumbnails are embedded) that shows, for every dataset with predictions under
`outputs/<model>/`, the input, the ground truth as the scorer loads it, the raw
prediction and the prediction after the scorer's own post-processing side by
side: the Otsu mask compared with the ground truth (white = correct, red = extra,
blue = missed; a legend is printed under each dataset title), the depth map aligned to the ground truth (pass `--alignment` as for
`evaluate`), or the detected red dots. Per-sample and aggregate scores are added when
`reports/<model>/<dataset>.json` exists (written by `evaluate --output`).
Samples can be filtered by id or query and sorted worst-first.

Pass several models (`--model a b`) to compare their predictions in one page
(`reports/compare.html`). At most 50 predicted samples per dataset are shown by
default; change this with `--n-samples` (0 for all).

To browse full runs without pre-rendering or writing a large HTML file, start
the on-demand local server instead (images and post-processing are rendered
lazily per request as you scroll, showing all predicted samples by default):

```bash
python -m probegen_eval serve --model nano-banana-2 --port 8000
```

## Citation

```bibtex
@inproceedings{bmvc26_probegen,
  title={Are Image Generators Zero-Shot Perceivers? A Rigorous Evaluation},
  author={Di, Shangzhe and Wang, Zhaokai and Xie, Weidi},
  booktitle={BMVC},
  year={2026}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). Manifests and data
keep the terms of their original datasets; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Contact: [dishangzhe@sjtu.edu.cn](mailto:dishangzhe@sjtu.edu.cn).
