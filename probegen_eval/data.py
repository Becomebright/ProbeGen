"""Benchmark manifests, shared task metadata and backend options."""

from dataclasses import dataclass, field
import json
from pathlib import Path

TASKS = {
    "nyuv2": "depth", "diode": "depth", "scannet": "depth", "kitti": "depth",
    "refcoco": "segmentation", "refcoco+": "segmentation", "refcocog": "segmentation",
    "ReasonSeg": "segmentation", "DRAM": "segmentation", "Manga109": "segmentation",
    "pixmo-points": "counting",
}

CLASS_NAMES = {
    "DRAM": {3: "bird", 4: "boat", 5: "bottle", 8: "cat", 9: "chair", 10: "cow",
             12: "dog", 13: "horse", 15: "person", 16: "pottedplant", 17: "sheep"},
    "Manga109": {3: "faces", 4: "characters", 5: "speech balloons", 6: "onomatopoeia"},
}


@dataclass
class Sample:
    id: str
    image: str          # input image, relative to the data root
    prediction: str     # prediction filename inside the output folder
    target: dict = field(default_factory=dict)
    query: str = ""


@dataclass
class BackendOptions:
    model_path: str | None = None
    base_model_path: str | None = None
    repo_dir: Path | None = None
    vllm_url: str = "http://127.0.0.1:8001/v1"
    vllm_model: str | None = None
    sam3_bpe: Path | None = None
    conf_thresh: float = 0.23
    num_pseudo_exemplars: int = 3
    device: str = "cuda"
    cpu_offload: bool = False


def sample_label(dataset, sample):
    """Return the natural-language target label or reasoning query for `sample`."""
    if dataset in CLASS_NAMES:
        return CLASS_NAMES[dataset][sample.target["class_id"]]
    return sample.query


def load_manifest(path, n_samples=None):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = [Sample(**record) for record in doc["samples"]]
    return samples[:n_samples] if n_samples else samples
