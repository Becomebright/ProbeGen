"""Generate predictions with the paper's default prompts and preprocessing."""

import base64
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from .data import CLASS_NAMES, TASKS, BackendOptions, sample_label
from .registry import get_model, register_model

MODELS = {  # name: (provider, model ID)
    "nano-banana-2": ("gemini", "gemini-3.1-flash-image-preview"),
    "nano-banana-pro": ("gemini", "gemini-3-pro-image-preview"),
    "nano-banana-2.1": ("gemini", "gemini-nano-banana-2.1"),
    "gpt-image-2": ("openai", "gpt-image-2"),
    "seedream-5.0": ("seedream", "doubao-seedream-5-0-260128"),
}
MLLMS = {  # counting only: the model answers with a number instead of an image
    "gemini-3.5-flash": ("gemini", "gemini-3.5-flash"),
    "gpt-5.4": ("openai", "gpt-5.4"),
    "claude-opus-4.7": ("anthropic", "claude-opus-4-7"),
}
DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "seedream": "https://ark.cn-beijing.volces.com/api/v3",
    "anthropic": "https://api.anthropic.com/v1",
}

PROMPTS = {
    "segmentation": "Segment {label}. Make the target object pure white and everything else pure black.",
    "reasoning": "{label}\nCreate a binary segmentation mask for the target object that satisfies "
                 "the above description. Make the target object pure white and everything else pure black.",
    "ood": "Segment all {label}. Make the target objects (one or more) pure white and everything else pure black.",
    "depth": "Create a grayscale depth map of this image: brighter = closer, darker = farther.",
    "counting": "Put one small solid red dot precisely on each {label} in this image. "
                "Use the same bright red color for every dot. Do not change anything else in the image.",
    "counting_mllm": "Count all objects of {label} in the image. Answer with a single integer only. "
                     "Do not include words, punctuation, reasoning steps, or explanations. "
                     "If uncertain, guess one integer.",
}
def render_prompt(dataset, sample, mllm=False):
    label = sample_label(dataset, sample)
    if mllm:
        return PROMPTS["counting_mllm"].format(label=label)
    if dataset == "ReasonSeg":
        return PROMPTS["reasoning"].format(label=label)
    if dataset in CLASS_NAMES:
        return PROMPTS["ood"].format(label=label)
    return PROMPTS[TASKS[dataset]].format(label=label)


def prepare_input(path):
    """Apply the EXIF orientation, resize to a 1024-pixel long side and encode as JPEG (quality 95)."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        w, h = image.size
        size = (1024, int(h * 1024 / w)) if w >= h else (int(w * 1024 / h), 1024)
        image = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        stream = BytesIO()
        image.save(stream, "JPEG", quality=95)
    return stream.getvalue()


def load_api_settings(provider, path=Path("api.local.yaml")):
    import yaml
    settings = ((yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}).get(provider) or {}
    key = str(settings.get("api_key") or "")
    if not key or key.startswith("<"):
        raise SystemExit(f"Set {provider}.api_key in {path} (copy api.sample.yaml first)")
    return settings.get("base_url", DEFAULT_BASE_URLS[provider]).rstrip("/"), key, settings.get("auth_mode")


def make_backend(provider, model, base_url, key, auth_mode, text=False):
    """Return a function (prompt, input JPEG bytes) -> image bytes, or the answer text if `text`."""
    import httpx
    b64 = lambda jpeg: base64.b64encode(jpeg).decode()
    if provider == "anthropic":
        client = httpx.Client(base_url=base_url + "/", timeout=300,
                              headers={"x-api-key": key, "anthropic-version": "2023-06-01"})

        def claude(prompt, jpeg):
            image = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64(jpeg)}}
            response = client.post("messages", json={"model": model, "max_tokens": 1024, "messages": [
                {"role": "user", "content": [image, {"type": "text", "text": prompt}]}]})
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
            return "".join(b["text"] for b in response.json()["content"] if b["type"] == "text")
        return claude

    if provider == "gemini":
        bearer = auth_mode == "bearer"
        client = httpx.Client(base_url=base_url + "/", timeout=300,
                              headers={"Authorization": f"Bearer {key}"} if bearer else {"x-goog-api-key": key})

        def gemini(prompt, jpeg):
            body = {"contents": [{"role": "user", "parts": [
                {"text": prompt}, {"inlineData": {"mimeType": "image/jpeg", "data": b64(jpeg)}}]}]}
            if not text:
                body["generationConfig"] = {"responseModalities": ["IMAGE"]}
            response = client.post(f"models/{model}:generateContent", json=body)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
            if text:
                parts = response.json()["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts if not p.get("thought"))
            for candidate in response.json().get("candidates", []):
                for part in candidate.get("content", {}).get("parts", []):
                    if "inlineData" in part and not part.get("thought"):   # skip intermediate "thought" images
                        return base64.b64decode(part["inlineData"]["data"])
            raise RuntimeError("response contains no image")
        return gemini

    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=base_url)

    def openai_compatible(prompt, jpeg):
        if text:
            response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(jpeg)}}]}])
            return response.choices[0].message.content
        if provider == "openai":
            response = client.images.edit(model=model, prompt=prompt, image=[("input.jpg", jpeg, "image/jpeg")])
        else:   # Seedream takes the input image as a data URL
            image = "data:image/jpeg;base64," + b64(jpeg)
            response = client.images.generate(model=model, prompt=prompt,
                                              extra_body={"image": image, "watermark": False})
        item = response.data[0]
        return base64.b64decode(item.b64_json) if item.b64_json else httpx.get(item.url, timeout=300).raise_for_status().content
    return openai_compatible


def _make_registered_api_backend(provider, model_id, text=False):
    def builder(_options):
        base_url, key, auth_mode = load_api_settings(provider)
        backend = make_backend(provider, model_id, base_url, key, auth_mode, text=text)
        backend._api_key = key
        return backend
    return builder


for _name, (_provider, _model_id) in MODELS.items():
    register_model(_name, kind="api", model_id=_model_id)(
        _make_registered_api_backend(_provider, _model_id, text=False)
    )

for _name, (_provider, _model_id) in MLLMS.items():
    register_model(_name, kind="mllm", task="counting", output="text", model_id=_model_id)(
        _make_registered_api_backend(_provider, _model_id, text=True)
    )


def generate(dataset, model, samples, data_root, output_dir, options=None):
    options = options or BackendOptions()
    spec = get_model(model)
    if spec.task and TASKS[dataset] != spec.task:
        raise SystemExit(f"{model} is a {spec.task} model and cannot run on {dataset}")
    mllm = spec.kind == "mllm"
    backend = spec.builder(options) if spec.kind in ("api", "mllm") else None
    key = getattr(backend, "_api_key", None)
    output_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for index, sample in enumerate(samples, 1):
        path = output_dir / sample.prediction
        if spec.output == "text":
            path = path.with_suffix(".txt")   # raw answer / count, parsed during evaluation
        status = "exists"
        if not path.exists():
            if backend is None:
                backend = spec.builder(options)
                key = getattr(backend, "_api_key", None)
            try:
                if spec.kind == "specialist":
                    content = backend(dataset, sample, data_root)
                elif spec.kind == "local":
                    jpeg = prepare_input(data_root / sample.image)
                    with Image.open(BytesIO(jpeg)) as img:
                        content = backend(render_prompt(dataset, sample, mllm), img.convert("RGB"))
                else:
                    content = backend(render_prompt(dataset, sample, mllm), prepare_input(data_root / sample.image))
                if isinstance(content, str):
                    path.write_text(content)
                elif isinstance(content, Image.Image):
                    image = content if content.mode in ("I;16", "L") else content.convert("RGB")
                    image.save(path, "PNG")
                else:
                    Image.open(BytesIO(content)).convert("RGB").save(path, "PNG")
                status = "ok"
            except Exception as error:
                failed += 1
                message = str(error).replace(key, "***") if key else str(error)
                status = f"failed ({type(error).__name__}: {message[:300]})"
        print(f"{dataset} {index}/{len(samples)} {sample.id}: {status}", flush=True)
    print(f"Done: {len(samples) - failed} of {len(samples)} predictions in {output_dir}"
          + (f"; rerun to retry {failed} failed" if failed else ""))
    return 1 if failed else 0
