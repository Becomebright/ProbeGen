"""Score a folder of predictions for one benchmark."""

from . import counting, depth, segmentation
from .data import TASKS


def evaluate(dataset, samples, data_root, predictions, alignment="least_square_disparity"):
    task_name = TASKS[dataset]
    task = {"segmentation": segmentation, "depth": depth, "counting": counting}[task_name]
    rows, missing, failed = [], [], []
    for sample in samples:
        path = predictions / sample.prediction
        if not path.is_file() and task_name == "counting":   # MLLM and CountGD++ counts are saved as text
            path = path.with_suffix(".txt")
        if not path.is_file():
            missing.append(sample.id)
            continue
        try:
            kwargs = {"alignment": alignment} if task is depth else {}
            rows.append({"id": sample.id, **task.score(dataset, sample, data_root, path, **kwargs)})
        except Exception as error:   # e.g. an unreadable prediction
            failed.append({"id": sample.id, "error": f"{type(error).__name__}: {error}"})
    return {"dataset": dataset, "selected": len(samples), "scored": len(rows),
            "metrics": task.aggregate(rows) if rows else {},
            "missing": missing, "failed": failed, "per_sample": rows}
