# Adding a New Model to ProbeGen

ProbeGen is designed so you can evaluate a new image generator, MLLM, or
perception specialist with minimal boilerplate. Pick the lightest option that
fits your workflow:

1. **Zero code (evaluate existing outputs)** — run your own inference script and
   pass the output folder to `python -m probegen_eval evaluate`.
2. **Zero code (vLLM-Omni / SGLang / OpenAI-compatible HTTP server)** — serve
   any image-editing model behind `/v1/images/edits` and use `--model vllm-omni`.
3. **External plugin (`--model-module`)** — write a ~15-line Python file with
   `@register_model(...)` without modifying ProbeGen's source tree.
4. **Built-in contribution** — add a `@register_model(...)` builder directly to
   `probegen_eval/local_models.py` or `probegen_eval/specialists.py`.

Run `python -m probegen_eval list-models` at any time to inspect all registered
models.

---

## Option 1: Evaluate Pre-Generated Predictions (No Code)

Save one prediction per sample in a directory, named by the `prediction` field
in `manifests/<dataset>.json` (PNG for images, or `.txt` for integer counts on
`pixmo-points`), then score it:

```bash
python -m probegen_eval evaluate --dataset ReasonSeg \
  --predictions /path/to/my-model/ReasonSeg --output reports/my-model.json
```

For depth models that output affine-invariant depth rather than disparity (like
Marigold), pass `--alignment least_square`. Both 8-bit grayscale and 16-bit PNG
(`I;16`) depth predictions are supported automatically.

---

## Option 2: vLLM-Omni / SGLang HTTP Server (No Code)

Any open-weight image-editing model served through an OpenAI-compatible
`/v1/images/edits` endpoint (for example via [vLLM-Omni](https://github.com/vllm-project/vllm-omni)
or [SGLang](https://docs.sglang.io/)) works out of the box.

For example, with a model served on port 8000:

```bash
# 1. Start the server
vllm serve <org>/<model> --omni --host 127.0.0.1 --port 8000

# 2. Generate and evaluate with ProbeGen
python -m probegen_eval generate --dataset ReasonSeg --model vllm-omni \
  --vllm-url http://127.0.0.1:8000/v1 --vllm-model <org>/<model> \
  --output-dir outputs/my-model/ReasonSeg --n-samples 5

python -m probegen_eval evaluate --dataset ReasonSeg \
  --predictions outputs/my-model/ReasonSeg --n-samples 5
```

The built-in `qwen-image-2.1` and `qwen-image-2.1-turbo` also switch to this HTTP client whenever `--vllm-model` is passed.

---

## Option 3: External Plugin File (`--model-module`)

You can register any custom model in a standalone Python file using
`@register_model` and load it at runtime with `--model-module`:

### Example A: Local Image Generator (Diffusers / PyTorch)

For `kind="local"` (the default), ProbeGen handles manifest loading, 1024-pixel
long-side JPEG preprocessing, prompt rendering, checkpoint resume, and PNG
saving. Your builder only returns `predict(prompt: str, image: PIL.Image.Image) -> PIL.Image.Image`:

```python
# my_generator.py
import torch
from PIL import Image
from probegen_eval import BackendOptions, register_model


@register_model("my-editor", model_id="org/my-editor-v1")
def make_my_editor(options: BackendOptions):
    from diffusers import AutoPipelineForImage2Image

    repo = options.model_path or "org/my-editor-v1"
    pipe = AutoPipelineForImage2Image.from_pretrained(repo, torch_dtype=torch.bfloat16)
    if options.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(options.device)

    def predict(prompt: str, image: Image.Image) -> Image.Image:
        with torch.inference_mode():
            return pipe(prompt=prompt, image=image, num_inference_steps=30).images[0]

    return predict
```

Run it without editing ProbeGen:

```bash
python -m probegen_eval list-models --model-module my_generator.py
python -m probegen_eval generate --dataset ReasonSeg \
  --model-module my_generator.py --model my-editor --n-samples 5
```

### Example B: Task-Specific Specialist Model

For `kind="specialist"`, specify `task="depth" | "segmentation" | "counting"`
(and `output="text"` if the model returns a count string instead of an image).
Your `predict(dataset, sample, data_root)` receives the raw `Sample` and
`data_root`:

```python
# my_depth_specialist.py
from PIL import Image
from probegen_eval import BackendOptions, register_model


@register_model("my-depth", kind="specialist", task="depth", model_id="org/my-depth")
def make_my_depth(options: BackendOptions):
    # Load your model once here
    def predict(dataset, sample, data_root) -> Image.Image:
        with Image.open(data_root / sample.image) as img:
            rgb = img.convert("RGB")
        # Return an 8-bit grayscale ("L") or 16-bit ("I;16") PIL Image
        return rgb.convert("L")

    return predict
```

### Example C: Counting MLLM (Text Output)

```python
# my_mllm.py
from probegen_eval import BackendOptions, register_model


@register_model("my-mllm", kind="mllm", task="counting", output="text", model_id="my-mllm-v1")
def make_my_mllm(options: BackendOptions):
    def predict(prompt: str, jpeg_bytes: bytes) -> str:
        # Send prompt + jpeg_bytes to your API/model and return raw text containing an integer
        return "42"

    return predict
```

---

## Option 4: Contributing a Built-In Model

To add a model permanently to ProbeGen, place a `@register_model(...)` builder
in:

- `probegen_eval/local_models.py` for general-purpose local image generators
- `probegen_eval/specialists.py` for task-specific specialist baselines
- `probegen_eval/generate.py` (`MODELS` or `MLLMS`) for hosted API models

No changes to `cli.py` or `generate.py`'s dispatch loop are required — the
registry automatically exposes the model to both `generate` and `list-models`.
Please also add the model's license terms to `THIRD_PARTY_NOTICES.md`.
