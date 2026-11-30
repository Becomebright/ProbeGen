"""Command line: `generate` predictions, `evaluate` them, `visualize` / `serve` them, or `list-models`."""

import argparse
import json
from pathlib import Path

from .data import TASKS, BackendOptions, load_manifest
from .generate import generate
from .registry import list_models, load_model_module


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m probegen_eval")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="Generate predictions through a hosted API, local generator or specialist")
    ev = sub.add_parser("evaluate", help="Score a folder of predictions")
    ls = sub.add_parser("list-models", help="List all registered models (including --model-module plugins)")

    viz = sub.add_parser("visualize", help="Build a self-contained HTML gallery of inputs, ground truth, "
                                           "predictions and per-sample scores")
    srv = sub.add_parser("serve", help="Serve an on-demand local gallery (renders post-processed images lazily, "
                                       "without pre-rendering or saving thumbnails)")

    for command in (viz, srv):
        command.add_argument("--model", nargs="+", required=True,
                             help="Folder name(s) under the outputs directory; several models are shown side by side")
        command.add_argument("--dataset", nargs="+", choices=TASKS, help="Default: every dataset with predictions")
        command.add_argument("--data-root", type=Path, default=Path("data"))
        command.add_argument("--outputs-dir", type=Path, default=Path("outputs"),
                             help="Holds <model>/<dataset>/ predictions")
        command.add_argument("--reports-dir", type=Path, default=Path("reports"),
                             help="Holds <model>/<dataset>.json reports from `evaluate --output` (optional)")
        command.add_argument("--thumb-size", type=int, default=512, help="Long side of rendered thumbnails in pixels")

    viz.add_argument("--n-samples", type=int, default=50,
                     help="Show at most N predicted samples per dataset (default: 50; 0 for all)")
    viz.add_argument("--output", type=Path,
                     help="Default: <reports-dir>/<model>/index.html, or <reports-dir>/compare.html for several models")

    srv.add_argument("--n-samples", type=int, default=0,
                     help="Show at most N predicted samples per dataset (default: 0 for all)")
    srv.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")

    for command in (gen, ev):
        command.add_argument("--dataset", choices=TASKS, required=True)
        command.add_argument("--data-root", type=Path, default=Path("data"))
        command.add_argument("--n-samples", type=int, help="Use only the first N samples")

    for command in (gen, ls):
        command.add_argument(
            "--model-module", action="append", default=[],
            help="Python file or module path that registers custom models via @register_model (repeatable)",
        )

    gen.add_argument("--model", required=True, help="Registered model name (run `list-models` to see all)")
    gen.add_argument("--output-dir", type=Path, help="Default: outputs/<model>/<dataset>")

    local_grp = gen.add_argument_group("local generator and specialist options")
    local_grp.add_argument("--model-path", help="Local weights directory/checkpoint or Hugging Face repo ID")
    local_grp.add_argument("--base-model-path", help="Base model path or HF repo ID (e.g. FLUX.1-dev for lotus-2)")
    local_grp.add_argument("--repo-dir", type=Path, help="Local checkout of third-party specialist repository")
    local_grp.add_argument("--device", default="cuda", help="Torch device for local models (default: cuda)")
    local_grp.add_argument("--cpu-offload", action="store_true",
                           help="Enable diffusers model CPU offloading to reduce GPU memory usage")

    server_grp = gen.add_argument_group("vLLM / OpenAI-compatible server options (vllm-omni, SAM3 agent)")
    server_grp.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1",
                            help="vLLM / SGLang server URL (default: http://127.0.0.1:8001/v1)")
    server_grp.add_argument("--vllm-model", help="Model name served by vLLM / SGLang")
    server_grp.add_argument("--sam3-bpe", type=Path, help="Path to SAM3 BPE vocab file (defaults to package asset)")

    gdpp_grp = gen.add_argument_group("CountGD++ options")
    gdpp_grp.add_argument("--conf-thresh", type=float, default=0.23, help="Detection confidence threshold")
    gdpp_grp.add_argument("--num-pseudo-exemplars", type=int, default=3,
                          help="Pseudo-exemplars for 2nd pass (0 for single-pass text-only)")

    ev.add_argument("--predictions", type=Path, required=True, help="Folder of predictions")
    ev.add_argument("--output", type=Path, help="Optional JSON report with per-sample scores")
    for command in (ev, viz, srv):
        command.add_argument("--alignment", choices=["least_square_disparity", "least_square"],
                             default="least_square_disparity",
                             help="Depth alignment space (use least_square for Marigold)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    for mod in getattr(args, "model_module", ()):
        load_model_module(mod)

    if args.command == "list-models":
        print(f"{'MODEL':24s} {'KIND':11s} {'TASK':13s} {'OUTPUT':7s} {'MODEL_ID'}")
        print("-" * 90)
        for spec in list_models():
            print(f"{spec.name:24s} {spec.kind:11s} {(spec.task or 'all'):13s} {spec.output:7s} {spec.model_id}")
        return 0

    if args.command == "visualize":
        from .visualize import build_gallery
        page, count = build_gallery(args.model, args.dataset, args.data_root, args.outputs_dir, args.reports_dir,
                                    n_samples=args.n_samples, thumb_size=args.thumb_size,
                                    alignment=args.alignment)
        if not count:
            raise SystemExit(f"No predictions found for {', '.join(args.model)} under {args.outputs_dir}")
        output = args.output or (args.reports_dir / args.model[0] / "index.html" if len(args.model) == 1
                                 else args.reports_dir / "compare.html")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(page, encoding="utf-8")
        print(f"Wrote {output} ({count} samples, {output.stat().st_size / 1e6:.1f} MB)")
        return 0

    if args.command == "serve":
        from .visualize import serve_gallery
        return serve_gallery(args.model, args.dataset, args.data_root, args.outputs_dir, args.reports_dir,
                             n_samples=args.n_samples, thumb_size=args.thumb_size,
                             alignment=args.alignment, host=args.host, port=args.port)

    samples = load_manifest(Path("manifests") / f"{args.dataset}.json", args.n_samples)
    if args.command == "generate":
        output_dir = args.output_dir or Path("outputs") / args.model / args.dataset
        options = BackendOptions(
            model_path=args.model_path,
            base_model_path=args.base_model_path,
            repo_dir=args.repo_dir,
            vllm_url=args.vllm_url,
            vllm_model=args.vllm_model,
            sam3_bpe=args.sam3_bpe,
            conf_thresh=args.conf_thresh,
            num_pseudo_exemplars=args.num_pseudo_exemplars,
            device=args.device,
            cpu_offload=args.cpu_offload,
        )
        return generate(args.dataset, args.model, samples, args.data_root, output_dir, options=options)

    from .evaluate import evaluate
    report = evaluate(args.dataset, samples, args.data_root, args.predictions, alignment=args.alignment)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("dataset", "selected", "scored", "metrics")}, indent=2))
    if report["missing"] or report["failed"]:
        print(f"Not scored: {len(report['missing'])} missing, {len(report['failed'])} failed"
              + (f" (see {args.output})" if args.output else ""))
    return 0
