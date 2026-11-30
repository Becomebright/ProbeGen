"""Unified model registry and external plugin loader for ProbeGen."""

from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
import sys
from typing import Callable


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str                 # "api", "local", "specialist", "mllm"
    builder: Callable         # (options: BackendOptions) -> callable
    task: str | None = None   # None = all tasks, or "depth" / "segmentation" / "counting"
    output: str = "image"     # "image" or "text"
    model_id: str = ""        # default model ID / Hugging Face repo ID


REGISTRY: dict[str, ModelSpec] = {}


def register_model(name: str, *, kind: str = "local", task: str | None = None,
                   output: str = "image", model_id: str = ""):
    """Register a model builder function ``builder(options: BackendOptions) -> predict_fn``."""
    if kind not in ("api", "local", "specialist", "mllm"):
        raise ValueError(f"Unknown model kind: {kind}")
    if output not in ("image", "text"):
        raise ValueError(f"Unknown output type: {output}")

    def decorator(builder: Callable) -> Callable:
        REGISTRY[name] = ModelSpec(name=name, kind=kind, builder=builder, task=task, output=output, model_id=model_id)
        return builder

    return decorator


def load_model_module(module_ref: str) -> None:
    """Import a user-provided Python file path or dotted module path that registers models."""
    path = Path(module_ref)
    if path.is_file():
        module_name = f"_probegen_plugin_{path.stem}_{abs(hash(path.resolve()))}"
        spec = importlib.util.spec_from_file_location(module_name, path.resolve())
        if spec is None or spec.loader is None:
            raise SystemExit(f"Cannot load model module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return
    try:
        importlib.import_module(module_ref)
    except Exception as error:
        raise SystemExit(f"Failed to import --model-module {module_ref!r}: {error}") from error


def ensure_builtin_models() -> None:
    from . import generate, local_models, specialists  # noqa: F401


def get_model(name: str) -> ModelSpec:
    ensure_builtin_models()
    if name not in REGISTRY:
        raise SystemExit(f"Unknown model {name!r}. Available models: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name]


def list_models() -> list[ModelSpec]:
    ensure_builtin_models()
    return list(REGISTRY.values())
