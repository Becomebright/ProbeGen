"""Specialist baseline models for depth estimation, segmentation and counting."""

import argparse
from functools import partial
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import types

import numpy as np
from PIL import Image

from .data import BackendOptions, sample_label
from .generate import prepare_input
from .local_models import _generator, _place_pipeline
from .registry import register_model


def _to_16bit_png(depth, val_min=0.0, val_max=1.0):
    rescaled = np.clip((depth - val_min) / (val_max - val_min), 0.0, 1.0)
    return Image.fromarray((rescaled * 65535.0).astype(np.uint16))


def _normalize_to_uint8_gray(array):
    low, high = float(array.min()), float(array.max())
    return Image.fromarray(((array - low) / (high - low + 1e-8) * 255.0).astype(np.uint8), mode="L")


def _extract_samtok_ids(text, codebook_depth=2):
    ids = [int(x) for x in re.findall(r"<\|mt_(\d{4})\|>", text)]
    if len(ids) % codebook_depth != 0:
        text = re.sub(r"(<\|mt_start\|>)(<\|mt_\d+\|>)(<\|mt_\d+\|>)(?:<\|mt_\d+\|>)+<\|mt_end\|>",
                      r"\1\2\3<|mt_end|>", text)
        text = re.sub(r"(<\|mt_start\|>)(<\|mt_\d+\|>)(<\|mt_end\|>)", r"\1\2<|mt_9999|><|mt_end|>", text)
        text = re.sub(r"(<\|mt_start\|>)(<\|mt_\d+\|>)(?!<\|mt_)", r"\1\2<|mt_9999|><|mt_end|>", text)
        ids = [int(x) for pair in re.findall(r"<\|mt_start\|><\|mt_(\d{4})\|><\|mt_(\d{4})\|><\|mt_end\|>", text)
               for x in pair]
    return ids


def _load_package_module(package_name, directory, module_name):
    """Import `directory/<module_name>.py` under a synthetic package to support relative imports."""
    directory = Path(directory).resolve()
    if package_name not in sys.modules:
        pkg = types.ModuleType(package_name)
        pkg.__path__ = [str(directory)]
        sys.modules[package_name] = pkg
    full_name = f"{package_name}.{module_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, directory / f"{module_name}.py")
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Cannot find {module_name}.py in {directory}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def _install_msda_fallback():
    """Register a pure-PyTorch GPU fallback when the legacy GroundingDINO CUDA op is absent."""
    try:
        import MultiScaleDeformableAttention  # noqa: F401
        return
    except ImportError:
        pass
    import torch
    import torch.nn.functional as F

    def _ms_deform_attn_forward(value, spatial_shapes, _level_start_index,
                                sampling_locations, attention_weights, _im2col_step):
        n, _, m, d = value.shape
        _, lq, _, lv, p, _ = sampling_locations.shape
        splits = value.split([int(h * w) for h, w in spatial_shapes], dim=1)
        grids = 2 * sampling_locations - 1
        sampled = []
        for lid, (h, w) in enumerate(spatial_shapes):
            v_l = splits[lid].flatten(2).transpose(1, 2).reshape(n * m, d, int(h), int(w))
            g_l = grids[:, :, :, lid].transpose(1, 2).flatten(0, 1)
            sampled.append(F.grid_sample(v_l, g_l, mode="bilinear", padding_mode="zeros", align_corners=False))
        attn = attention_weights.transpose(1, 2).reshape(n * m, 1, lq, lv * p)
        return (torch.stack(sampled, dim=-2).flatten(-2) * attn).sum(-1).view(n, m * d, lq).transpose(1, 2).contiguous()

    shim = types.ModuleType("MultiScaleDeformableAttention")
    shim.ms_deform_attn_forward = _ms_deform_attn_forward
    sys.modules["MultiScaleDeformableAttention"] = shim


@register_model("depth-anything-v2", kind="specialist", task="depth",
                model_id="depth-anything/Depth-Anything-V2-Large-hf")
def _make_depth_anything_v2(options: BackendOptions):
    import torch
    if options.model_path and str(options.model_path).endswith(".pth"):
        if not options.repo_dir:
            raise SystemExit("Pass --repo-dir pointing to Depth-Anything-V2 when using a .pth checkpoint")
        import cv2
        dpt = _load_package_module("_probegen_da2", options.repo_dir, "dpt")
        da2 = dpt.DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
        da2.load_state_dict(torch.load(options.model_path, map_location="cpu", weights_only=True))
        da2 = da2.to(options.device).eval()

        def da2_pth(dataset, sample, data_root):
            with torch.inference_mode():
                return _normalize_to_uint8_gray(da2.infer_image(cv2.imread(str(data_root / sample.image))))
        return da2_pth

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    repo = str(options.model_path or "depth-anything/Depth-Anything-V2-Large-hf")
    processor = AutoImageProcessor.from_pretrained(repo)
    da2 = AutoModelForDepthEstimation.from_pretrained(repo).to(options.device).eval()

    def da2_hf(dataset, sample, data_root):
        with Image.open(data_root / sample.image) as img:
            inputs = processor(images=img.convert("RGB"), return_tensors="pt").to(options.device)
        with torch.inference_mode():
            depth = da2(**inputs).predicted_depth[0].float().cpu().numpy()
        return _normalize_to_uint8_gray(depth)
    return da2_hf


@register_model("marigold", kind="specialist", task="depth", model_id="prs-eth/marigold-depth-v1-1")
def _make_marigold(options: BackendOptions):
    import diffusers
    import torch

    repo = str(options.model_path or "prs-eth/marigold-depth-v1-1")
    pipeline = _place_pipeline(diffusers.MarigoldDepthPipeline.from_pretrained(repo),
                               options.device, options.cpu_offload)
    generator = _generator(options.device, 2024)

    def marigold(dataset, sample, data_root):
        with Image.open(BytesIO(prepare_input(data_root / sample.image))) as img:
            image = img.convert("RGB")
        with torch.inference_mode():
            depth = pipeline(image, num_inference_steps=4, generator=generator).prediction[0]
        return _to_16bit_png(depth[:, :, 0])
    return marigold


@register_model("lotus-2", kind="specialist", task="depth", model_id="haodongli/Lotus-2")
def _make_lotus2(options: BackendOptions):
    import torch
    if not options.repo_dir:
        raise SystemExit("lotus-2 requires --repo-dir pointing to a local checkout of EnVision-Research/Lotus-2")
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel
    import peft  # noqa: F401

    lotus_pipeline_mod = _load_package_module("_probegen_lotus2", options.repo_dir, "pipeline")
    lotus_utils_mod = _load_package_module("_probegen_lotus2", options.repo_dir, "utils")
    base_repo = str(options.base_model_path or "black-forest-labs/FLUX.1-dev")
    weights_dir = Path(options.model_path or options.repo_dir)
    ckpt = lambda name: str(weights_dir / name) if (weights_dir / name).is_file() else None

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base_repo, subfolder="scheduler", num_train_timesteps=10)
    transformer = FluxTransformer2DModel.from_pretrained(base_repo, subfolder="transformer")
    transformer.requires_grad_(False).to(device=options.device, dtype=torch.bfloat16)
    transformer, lcm = lotus_utils_mod.load_lora_and_lcm_weights(
        transformer,
        ckpt("lotus-2_core_predictor_depth.safetensors"),
        ckpt("lotus-2_lcm_depth.safetensors"),
        ckpt("lotus-2_detail_sharpener_depth.safetensors"),
        "depth",
    )
    pipeline = lotus_pipeline_mod.Lotus2Pipeline.from_pretrained(
        base_repo, scheduler=scheduler, transformer=transformer, torch_dtype=torch.bfloat16
    )
    pipeline.local_continuity_module = lcm
    pipeline = _place_pipeline(pipeline, options.device, options.cpu_offload)

    def lotus2(dataset, sample, data_root):
        with Image.open(BytesIO(prepare_input(data_root / sample.image))) as img:
            image_np = np.asarray(img.convert("RGB"), dtype=np.float32)
        image_ts = (torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0).to(options.device)
        max_edge = max(image_ts.shape[2:])
        process_res = 1024 if max_edge > 1024 else (512 if max_edge < 512 else None)
        with torch.inference_mode():
            pred = pipeline(rgb_in=image_ts, prompt="", num_inference_steps=10,
                            output_type="np", process_res=process_res).images[0]
        return _to_16bit_png(pred.mean(axis=-1))
    return lotus2


def _make_sam3_agent(name, default_vlm, options: BackendOptions):
    if not options.model_path:
        raise SystemExit(f"{name} requires --model-path pointing to the SAM3 checkpoint (sam3.pt)")
    try:
        from pycocotools import mask as coco_mask
        import sam3 as sam3_pkg
        from sam3.agent.client_llm import send_generate_request as send_generate_request_orig
        from sam3.agent.client_sam3 import call_sam_service as call_sam_service_orig
        from sam3.agent.inference import run_single_image_inference
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
    except ImportError as error:
        raise SystemExit(f"Missing dependency for {name} ({error}). Install https://github.com/Becomebright/sam3.") from error

    bpe_path = str(options.sam3_bpe or (Path(sam3_pkg.__file__).resolve().parent / "assets/bpe_simple_vocab_16e6.txt.gz"))
    processor = Sam3Processor(build_sam3_image_model(checkpoint_path=str(options.model_path), bpe_path=bpe_path))
    served_model = options.vllm_model or default_vlm
    vllm_config = {"model": served_model, "api_key": "DUMMY_API_KEY",
                   "name": name.replace("-", "_"), "server_url": options.vllm_url}
    send_generate_request = partial(send_generate_request_orig, server_url=options.vllm_url,
                                    model=served_model, api_key="DUMMY_API_KEY")
    call_sam_service = partial(call_sam_service_orig, sam3_processor=processor)

    def sam3_agent(dataset, sample, data_root):
        prompt = sample_label(dataset, sample)
        jpeg = prepare_input(data_root / sample.image)
        last_error = None
        with tempfile.TemporaryDirectory(prefix="probegen_sam3_") as tmp_dir:
            input_path = Path(tmp_dir) / "input.jpg"
            input_path.write_bytes(jpeg)
            agent_dir = Path(tmp_dir) / "agent_output"
            agent_dir.mkdir()
            for _ in range(3):
                try:
                    out_path = run_single_image_inference(
                        str(input_path), prompt, vllm_config, send_generate_request, call_sam_service,
                        debug=True, output_dir=str(agent_dir),
                    )
                    if not out_path:
                        continue
                    pred_json = json.loads(Path(out_path).with_suffix(".json").read_text())
                except Exception as error:
                    last_error = error
                    continue
                if not pred_json.get("pred_masks"):
                    continue
                rle = {"size": [pred_json["orig_img_h"], pred_json["orig_img_w"]], "counts": pred_json["pred_masks"][0]}
                return Image.fromarray(coco_mask.decode(rle).astype(np.uint8) * 255, mode="L")
        detail = f" (last error: {type(last_error).__name__}: {last_error})" if last_error else ""
        raise RuntimeError(f"SAM3 agent returned no predicted mask{detail}")
    return sam3_agent


@register_model("sam3-qwen3-vl-8b", kind="specialist", task="segmentation", model_id="Qwen/Qwen3-VL-8B-Thinking")
def _make_sam3_8b(options: BackendOptions):
    return _make_sam3_agent("sam3-qwen3-vl-8b", "Qwen/Qwen3-VL-8B-Thinking", options)


@register_model("sam3-qwen3-vl-32b", kind="specialist", task="segmentation", model_id="Qwen/Qwen3-VL-32B-Thinking-FP8")
def _make_sam3_32b(options: BackendOptions):
    return _make_sam3_agent("sam3-qwen3-vl-32b", "Qwen/Qwen3-VL-32B-Thinking-FP8", options)


@register_model("samtok", kind="specialist", task="segmentation", model_id="zhouyik/Qwen3-VL-8B-SAMTok")
def _make_samtok(options: BackendOptions):
    import torch
    if not options.repo_dir or not options.model_path:
        raise SystemExit("samtok requires --repo-dir (SAMTok code) and --model-path (Qwen3-VL-8B-SAMTok weights)")
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    root_dir = Path(options.model_path).resolve()
    samtok_mod = _load_package_module("_probegen_samtok", options.repo_dir, "model")
    vlm = Qwen3VLForConditionalGeneration.from_pretrained(str(root_dir), torch_dtype="auto").to(options.device).eval()
    vlm_processor = AutoProcessor.from_pretrained(str(root_dir))
    codebook_size, codebook_depth = 256, 2
    vq_cfg = samtok_mod.VQ_SAM2Config(
        sam2_config=samtok_mod.SAM2Config(ckpt_path=str(root_dir / "sam2.1_hiera_large.pt")),
        codebook_size=codebook_size, codebook_depth=codebook_depth, shared_codebook=False, latent_dim=256,
    )
    vq_sam2 = samtok_mod.VQ_SAM2(vq_cfg).to(options.device).eval()
    vq_sam2.load_state_dict(torch.load(root_dir / "mask_tokenizer_256x2.pth", map_location="cpu", weights_only=True))

    def samtok(dataset, sample, data_root):
        query = sample_label(dataset, sample)
        prompt = query if dataset == "ReasonSeg" else f"Please segment {query} in this image."
        jpeg = prepare_input(data_root / sample.image)
        with tempfile.TemporaryDirectory(prefix="probegen_samtok_") as tmp_dir:
            input_path = Path(tmp_dir) / "input.jpg"
            input_path.write_bytes(jpeg)
            with Image.open(input_path) as img:
                image = img.convert("RGB")
            ori_w, ori_h = image.size
            messages = [{"role": "user", "content": [
                {"type": "image", "image": str(input_path)}, {"type": "text", "text": prompt},
            ]}]
            inputs = vlm_processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            ).to(vlm.device)
            with torch.inference_mode():
                generated = vlm.generate(**inputs, max_new_tokens=512, do_sample=False, top_p=1.0)
            trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
            text = vlm_processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            quant_ids = _extract_samtok_ids(text, codebook_depth)
            batch_size = len(quant_ids) // codebook_depth
            if batch_size == 0:
                return Image.fromarray(np.zeros((ori_h, ori_w), dtype=np.uint8), mode="L")
            remap = [[quant_ids[i * 2], quant_ids[i * 2 + 1] - codebook_size
                      if 0 <= quant_ids[i * 2 + 1] - codebook_size < codebook_size else -1]
                     for i in range(batch_size)]
            resized = np.array(image.resize((1024, 1024)), copy=True)
            pixels = torch.from_numpy(resized).permute(2, 0, 1).contiguous().unsqueeze(0)
            pixels = pixels.to(vq_sam2.dtype).to(vq_sam2.device).repeat(batch_size, 1, 1, 1)
            with torch.inference_mode():
                masks = vq_sam2.forward_with_codes(pixels, torch.LongTensor(remap).to(vq_sam2.device))
                masks = torch.nn.functional.interpolate(masks, size=(ori_h, ori_w), mode="bilinear")
            return Image.fromarray((masks[:, 0] > 0.5).cpu().numpy().any(axis=0).astype(np.uint8) * 255, mode="L")
    return samtok


@register_model("countgd++", kind="specialist", task="counting", output="text",
                model_id="https://github.com/niki-amini-naieni/CountGDPlusPlus")
def _make_countgdpp(options: BackendOptions):
    import torch
    if not options.repo_dir:
        raise SystemExit("countgd++ requires --repo-dir pointing to a local checkout of CountGDPlusPlus")
    repo_path = Path(options.repo_dir).resolve()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    orig_cwd = os.getcwd()
    try:
        os.chdir(repo_path)
        _install_msda_fallback()
        import datasets.transforms_app as T
        from models.GroundingDINO import groundingdino_app
        from util.misc import nested_tensor_from_tensor_list
        from util.slconfig import SLConfig

        cfg = SLConfig.fromfile("cfg_app.py")
        cfg.merge_from_dict({"text_encoder_type": "checkpoints/bert-base-uncased"})
        gd_args = argparse.Namespace(
            device=options.device,
            pretrain_model_path=str(options.model_path or "checkpoints/countgd_plusplus.pth"),
            fix_size=False, **cfg._cfg_dict.to_dict(),
        )
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        gd_model, _, _ = groundingdino_app.build_groundingdino(gd_args)
        checkpoint = torch.load(gd_args.pretrain_model_path, map_location="cpu", weights_only=False)["model"]
        gd_model.load_state_dict(checkpoint, strict=False)
        gd_model = gd_model.to(options.device).eval()
        transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        ])
    finally:
        os.chdir(orig_cwd)

    def countgdpp(dataset, sample, data_root):
        label = sample.query.strip()
        with Image.open(data_root / sample.image) as img:
            input_image, target = transform(img.convert("RGB"), {"exemplars": torch.tensor([])})
        input_image = input_image.to(options.device)
        nested = nested_tensor_from_tensor_list(input_image.unsqueeze(0))
        exemplars = [target["exemplars"].to(options.device)]
        caption = label + " ."
        with torch.inference_mode():
            outputs = gd_model(nested, nested, exemplars, [], [], captions=[caption])
            if options.num_pseudo_exemplars > 0 and label:
                logits_s, boxes_s, tok = outputs["pred_logits"][0].sigmoid(), outputs["pred_boxes"][0], outputs["token"][0]
                start = caption.find(label)
                beg, end = tok.char_to_token(start), tok.char_to_token(start + len(label) - 1)
                if beg is not None and end is not None:
                    scores = logits_s[:, beg:end + 1].max(dim=-1).values
                    keep = scores > options.conf_thresh
                    if keep.any():
                        top = boxes_s[keep][torch.sort(scores[keep], descending=True)[1][:options.num_pseudo_exemplars]]
                        h, w = input_image.shape[-2:]
                        cx, cy, bw, bh = top[:, 0] * w, top[:, 1] * h, top[:, 2] * w, top[:, 3] * h
                        pseudo = [torch.stack([(cx - bw / 2).clamp(0, w), (cy - bh / 2).clamp(0, h),
                                               (cx + bw / 2).clamp(0, w), (cy + bh / 2).clamp(0, h)], dim=-1)]
                    else:
                        pseudo = [torch.empty((0, 4), device=options.device)]
                    outputs = gd_model(nested, nested, pseudo, [], [], captions=[caption])
            scores = outputs["pred_logits"][0].sigmoid().max(dim=-1).values
            return str(int((scores > options.conf_thresh).sum().item()))
    return countgdpp
