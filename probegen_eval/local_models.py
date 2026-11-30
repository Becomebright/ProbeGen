"""Local open-weight image generators run via diffusers (or vLLM-Omni HTTP server)."""

import base64
from io import BytesIO

from PIL import Image

from .data import BackendOptions
from .registry import register_model


def _place_pipeline(pipeline, device, cpu_offload):
    if cpu_offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def _generator(device, seed):
    import torch
    gen_device = device if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    return torch.Generator(device=gen_device).manual_seed(seed)


def _make_vllm_omni_edit_backend(default_model, options):
    """Call an OpenAI-compatible /v1/images/edits server (e.g. vLLM-Omni or SGLang)."""
    import httpx
    from openai import OpenAI

    base_url = options.vllm_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    model_id = options.vllm_model or options.model_path or default_model
    client = OpenAI(api_key="EMPTY", base_url=base_url, http_client=httpx.Client(timeout=1800, trust_env=False))

    def predict(prompt: str, image: Image.Image) -> Image.Image:
        buf = BytesIO()
        image.convert("RGB").save(buf, "PNG")
        item = client.images.edit(
            model=model_id, prompt=prompt,
            image=[("input.png", buf.getvalue(), "image/png")], response_format="b64_json",
        ).data[0]
        raw = base64.b64decode(item.b64_json) if item.b64_json else httpx.get(
            item.url, timeout=300, trust_env=False
        ).raise_for_status().content
        with Image.open(BytesIO(raw)) as out:
            return out.convert("RGB")
    return predict


@register_model("vllm-omni", model_id="vllm-omni-server")
def _make_vllm_omni(options: BackendOptions):
    model = options.vllm_model or options.model_path
    if not model:
        raise SystemExit("vllm-omni requires --vllm-model (or --model-path) matching the served model name")
    return _make_vllm_omni_edit_backend(model, options)


@register_model("qwen-image-edit-2511", model_id="Qwen/Qwen-Image-Edit-2511")
def _make_qwen_image_edit(options: BackendOptions):
    import torch
    from diffusers import QwenImageEditPlusPipeline

    repo = str(options.model_path or "Qwen/Qwen-Image-Edit-2511")
    pipeline = _place_pipeline(
        QwenImageEditPlusPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16),
        options.device, options.cpu_offload,
    )

    def predict(prompt: str, image: Image.Image) -> Image.Image:
        with torch.inference_mode():
            return pipeline(
                image=[image], prompt=prompt, generator=torch.Generator().manual_seed(0),
                true_cfg_scale=4.0, negative_prompt=" ", num_inference_steps=40,
                guidance_scale=1.0, num_images_per_prompt=1,
            ).images[0]
    return predict


@register_model("flux-2-dev", model_id="diffusers/FLUX.2-dev-bnb-4bit")
def _make_flux2(options: BackendOptions):
    import torch
    from diffusers import AutoModel, Flux2Pipeline
    from transformers import Mistral3ForConditionalGeneration

    repo = str(options.model_path or "diffusers/FLUX.2-dev-bnb-4bit")
    text_encoder = Mistral3ForConditionalGeneration.from_pretrained(
        repo, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="cpu"
    )
    transformer = AutoModel.from_pretrained(
        repo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map="cpu"
    )
    pipeline = _place_pipeline(
        Flux2Pipeline.from_pretrained(
            repo, text_encoder=text_encoder, transformer=transformer, torch_dtype=torch.bfloat16
        ),
        options.device, options.cpu_offload,
    )

    def predict(prompt: str, image: Image.Image) -> Image.Image:
        with torch.inference_mode():
            return pipeline(
                prompt=prompt, image=[image], generator=_generator(options.device, 42),
                num_inference_steps=50, guidance_scale=4,
            ).images[0]
    return predict


def _make_qwen_image_21_backend(default_repo, options, **call_kwargs):
    """Qwen-Image-2.1 family: diffusers QwenImage21Pipeline, or vLLM-Omni when --vllm-model is passed."""
    if options.vllm_model:
        return _make_vllm_omni_edit_backend(default_repo, options)
    import torch
    try:
        from diffusers import QwenImage21Pipeline
    except ImportError as error:
        raise SystemExit(
            f"Failed to import QwenImage21Pipeline ({error}). "
            "Requires transformers>=5.17 and latest diffusers from GitHub (or use --vllm-url / --vllm-model)."
        ) from error
    repo = str(options.model_path or default_repo)
    pipeline = _place_pipeline(
        QwenImage21Pipeline.from_pretrained(repo, torch_dtype=torch.bfloat16),
        options.device, options.cpu_offload,
    )

    def predict(prompt: str, image: Image.Image) -> Image.Image:
        with torch.inference_mode():
            return pipeline(
                prompt=prompt, image=image, generator=_generator(options.device, 42), **call_kwargs
            ).images[0]
    return predict


@register_model("qwen-image-2.1", model_id="Qwen/Qwen-Image-2.1")
def _make_qwen_image_21(options: BackendOptions):
    return _make_qwen_image_21_backend("Qwen/Qwen-Image-2.1", options, num_inference_steps=40)


@register_model("qwen-image-2.1-turbo", model_id="Qwen/Qwen-Image-2.1-Turbo")
def _make_qwen_image_21_turbo(options: BackendOptions):
    # The checkpoint's preset 8-step sigma schedule sets the step count; do not pass num_inference_steps.
    return _make_qwen_image_21_backend("Qwen/Qwen-Image-2.1-Turbo", options)
