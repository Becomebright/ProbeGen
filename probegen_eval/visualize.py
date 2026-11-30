"""Self-contained HTML gallery: input, ground truth, raw and post-processed predictions, scores.

Post-processing is the scorers' own (`segmentation.binarize`, `depth.align`, `counting.detect_dots`),
so the gallery shows exactly what is scored.
"""

import base64
from functools import cache, lru_cache
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import counting, depth, segmentation
from .data import TASKS, load_manifest, sample_label

INVALID_COLOR = (58, 44, 92)    # depth pixels without ground truth
CONTOUR_COLOR = (255, 214, 0)   # outline of the ground-truth mask
FALSE_POSITIVE = (232, 72, 60)  # predicted but not in the ground truth
FALSE_NEGATIVE = (64, 128, 240) # in the ground truth but not predicted
DOT_COLOR = (0, 255, 255)       # ring around each detected red dot

LEGENDS = {  # task: [(color or None, meaning)], shown under each dataset title
    "segmentation": [(CONTOUR_COLOR, "ground-truth outline"), ((255, 255, 255), "Otsu mask: correct"),
                     (FALSE_POSITIVE, "extra (predicted, not in ground truth)"),
                     (FALSE_NEGATIVE, "missed (in ground truth, not predicted)")],
    "depth": [(None, "ground truth and aligned prediction share one scale: brighter = closer"),
              (INVALID_COLOR, "no valid ground truth (not scored)")],
    "counting": [(DOT_COLOR, "red dot counted by the scorer")],
}


def jpeg_bytes(image, size):
    """Encode `image` as JPEG (long side capped at `size` when `size > 0`)."""
    image = image.convert("RGB")
    if size:
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
    stream = BytesIO()
    image.save(stream, "JPEG", quality=82, optimize=True)
    return stream.getvalue()


def data_uri(image, size):
    """JPEG thumbnail (long side `size`) as a data URI."""
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes(image, size)).decode()


def load_prediction(path):
    with Image.open(path) as image:
        if image.mode.startswith("I;16"):   # 16-bit depth PNG (Marigold, Lotus-2)
            return Image.fromarray((np.asarray(image) / 257).astype(np.uint8))
        return image.convert("RGB")


def disparity_range(gt, valid):
    """Display range shared by the ground truth and the aligned prediction."""
    if not valid.any():
        return 0.0, 1.0
    low, high = np.percentile(1.0 / gt[valid], [1, 99])
    return float(low), float(max(high, low + 1e-8))


def render_depth(metric, shown, limits, size):
    """Metric depth as grayscale disparity (brighter = closer); pixels outside `shown` are tinted."""
    low, high = limits
    gray = np.zeros(metric.shape, np.uint8)
    gray[shown] = np.clip((1.0 / metric[shown] - low) / (high - low), 0, 1) * 235 + 20
    if shown.mean() < 0.5:   # sparse LiDAR (KITTI): thicken the points so they survive downscaling
        kernel = np.ones((max(3, round(2 * max(metric.shape) / size)) | 1,) * 2, np.uint8)
        gray = cv2.dilate(gray, kernel)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[gray == 0] = INVALID_COLOR
    return Image.fromarray(rgb)


def render_mask_target(image_path, mask, size):
    """Input image dimmed outside the ground-truth mask, with the mask outlined."""
    with Image.open(image_path) as image:
        base = ImageOps.exif_transpose(image).convert("RGB")
    base = base.resize(mask.shape[::-1], Image.Resampling.BILINEAR)
    base.thumbnail((size, size), Image.Resampling.LANCZOS)
    small = cv2.resize(mask.astype(np.uint8), base.size, interpolation=cv2.INTER_AREA)
    pixels = np.asarray(base).astype(np.float32)
    pixels[small == 0] *= 0.3
    pixels = np.ascontiguousarray(pixels.astype(np.uint8))
    contours, _ = cv2.findContours(small, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(pixels, contours, -1, CONTOUR_COLOR, 2)
    return Image.fromarray(pixels)


def render_error_map(prediction, target):
    """Binarized prediction against the ground truth: white = correct, red = extra, blue = missed."""
    rgb = np.zeros((*target.shape, 3), np.uint8)
    rgb[prediction & target] = 255
    rgb[prediction & ~target] = FALSE_POSITIVE
    rgb[~prediction & target] = FALSE_NEGATIVE
    return Image.fromarray(rgb)


def render_dots(image, dots):
    """Prediction with a ring around every red dot the scorer counted."""
    pixels = image.copy()
    for x, y, radius in dots:
        cv2.circle(pixels, (round(x), round(y)), round(max(radius * 2, 10)), DOT_COLOR, 3, cv2.LINE_AA)
    return Image.fromarray(pixels)


def describe_score(task, row):
    """Return (text, badness) for one per-sample report row; larger badness = worse."""
    if task == "segmentation":
        return f"IoU {row['iou']:.3f}", 1 - row["iou"]
    if task == "depth":
        return f"AbsRel {row['abs_rel']:.3f}", row["abs_rel"]
    error = row["prediction"] - row["ground_truth"]
    return f"count {row['prediction']} ({error:+d})", abs(error)


def figure(caption, make_image, size, note=""):
    """One gallery cell; a failure to load is shown in place instead of aborting the page."""
    try:
        body = f'<img loading="lazy" src="{data_uri(make_image(), size)}" alt="{escape(caption)}">'
    except Exception as error:
        body = f'<div class="na">{escape(type(error).__name__)}: {escape(str(error))}</div>'
    note = f'<span class="score">{escape(note)}</span>' if note else ""
    return f'<figure>{body}<figcaption><span>{escape(caption)}</span>{note}</figcaption></figure>'


def url_figure(caption, src, note=""):
    """One gallery cell whose image is loaded lazily from `src`."""
    body = f'<img loading="lazy" src="{escape(src, quote=True)}" alt="{escape(caption)}">'
    note = f'<span class="score">{escape(note)}</span>' if note else ""
    return f'<figure>{body}<figcaption><span>{escape(caption)}</span>{note}</figcaption></figure>'


def text_figure(caption, text, note=""):
    note = f'<span class="score">{escape(note)}</span>' if note else ""
    return (f'<figure><div class="na">{escape(text)}</div>'
            f'<figcaption><span>{escape(caption)}</span>{note}</figcaption></figure>')


def find_prediction(folder, sample):
    path = folder / sample.prediction
    if path.is_file():
        return path
    text = path.with_suffix(".txt")   # MLLM and CountGD++ counts are saved as text
    return text if text.is_file() else None


def load_report(path):
    """Return (aggregate metrics, per-sample rows by id, failures by id) or empty dicts."""
    if not path.is_file():
        return {}, {}, {}
    report = json.loads(path.read_text())
    return (report.get("metrics", {}),
            {row["id"]: row for row in report.get("per_sample", [])},
            {row["id"]: row["error"] for row in report.get("failed", [])})


def _depth_target(dataset, sample, data_root):
    gt, valid, lower, upper = depth.load_target(dataset, sample, data_root)
    return gt, valid, lower, upper, disparity_range(gt, valid)


def _post_caption(task, model, row=None):
    if task == "depth":
        return f"{model} · aligned to GT"
    if task == "segmentation":
        return f"{model} · Otsu mask vs ground truth"
    return f"{model} · {row['prediction']} detected dots" if row else f"{model} · detected dots"


def _render_cell(dataset, sample, kind, data_root, size, alignment, pred_path=None, depth_target=None, seg_masks=None):
    """Render one gallery image cell; used by both static HTML generation and the on-demand server."""
    task = TASKS[dataset]
    if kind == "input":
        with Image.open(data_root / sample.image) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    if kind == "gt":
        if task == "depth":
            gt, valid, _, _, limits = depth_target()
            return render_depth(gt, valid, limits, size)
        if task == "segmentation":
            return render_mask_target(data_root / sample.image, seg_masks()[0], size)
        raise KeyError(f"No ground-truth image for task: {task}")
    if kind == "pred":
        return load_prediction(pred_path)
    if kind == "post":
        if task == "depth":
            gt, valid, lower, upper, limits = depth_target()
            metric = depth.align(gt, valid, depth.load_prediction(dataset, sample, data_root, pred_path),
                                 lower, upper, alignment)
            return render_depth(metric, np.ones(gt.shape, bool), limits, size)
        if task == "segmentation":
            target_mask, ignore = seg_masks()
            return render_error_map(segmentation.binarize(pred_path, target_mask.shape, ignore), target_mask)
        image, found = counting.detect_dots(sample, data_root, pred_path)
        return render_dots(image, found)
    raise KeyError(f"Unknown image kind: {kind}")


def dataset_section(dataset, models, data_root, outputs_dir, reports_dir, manifests_dir, n_samples, size,
                    alignment, live=False):
    """HTML for one dataset and the selected samples; ("", []) if there are no predictions."""
    task = TASKS[dataset]
    folders = {model: outputs_dir / model / dataset for model in models}
    if not any(folder.is_dir() for folder in folders.values()):
        return "", []
    samples = [s for s in load_manifest(manifests_dir / f"{dataset}.json")
               if any(find_prediction(folder, s) for folder in folders.values())]
    if not samples:
        return "", []
    available = len(samples)
    if n_samples:
        samples = samples[:n_samples]
    reports = {model: load_report(reports_dir / model / f"{dataset}.json") for model in models}

    cards = []
    for order, sample in enumerate(samples):
        depth_target = cache(lambda s=sample: _depth_target(dataset, s, data_root))
        seg_masks = cache(lambda s=sample: segmentation.load_masks(dataset, s, data_root))

        def cell(caption, kind, model=None, pred_path=None, note=""):
            if live:
                return url_figure(caption, _img_url(dataset, order, kind, model), note)
            return figure(
                caption,
                lambda: _render_cell(dataset, sample, kind, data_root, size, alignment,
                                     pred_path, depth_target, seg_masks),
                size, note,
            )

        figures = [cell("Input", "input")]
        target_note = ""
        if task == "depth":
            figures.append(cell("Ground truth (brighter = closer)", "gt"))
        elif task == "segmentation":
            figures.append(cell("Ground truth", "gt"))
        else:
            target_note = f"GT count {sample.target['count']}"

        badness = None
        for model in models:
            _, rows, failures = reports[model]
            note = ""
            if sample.id in rows:
                note, score = describe_score(task, rows[sample.id])
                badness = score if badness is None else badness
            elif sample.id in failures:
                note = "failed: " + failures[sample.id]
            path = find_prediction(folders[model], sample)
            if path is None:
                figures.append(text_figure(model, "no prediction"))
            elif path.suffix == ".txt":
                figures.append(text_figure(model, path.read_text().strip()[:500], note))
            else:
                figures.append(cell(model, "pred", model, path, note))
                figures.append(cell(_post_caption(task, model, rows.get(sample.id)), "post", model, path))

        label = sample_label(dataset, sample)
        query = f'<span class="query">{escape(label)}</span>' if label else ""
        target_badge = f'<span class="score">{escape(target_note)}</span>' if target_note else ""
        cards.append(
            f'<article class="card" data-order="{order}" data-bad="{"" if badness is None else badness}">'
            f'<header><code>{escape(sample.id)}</code>{query}{target_badge}</header>'
            f'<div class="row" style="--n:{len(figures)}">{"".join(figures)}</div></article>')

    metrics = []
    for model in models:
        values = " · ".join(f"{name} {value:.4g}" for name, value in reports[model][0].items())
        metrics.append(f'<span class="metric"><b>{escape(model)}</b> {escape(values or "not evaluated")}</span>')
    shown = f"{len(samples)} of {available} predicted samples" if len(samples) < available else f"{available} samples"
    legend = "".join(
        "<span>" + (f'<i style="background:rgb{color}"></i>' if color else "") + f"{escape(text)}</span>"
        for color, text in LEGENDS[task])
    html = (f'<section id="{escape(dataset)}"><h2>{escape(dataset)}<small>{task} · {shown}</small></h2>'
            f'<p class="metrics">{"".join(metrics)}</p><p class="legend">{legend}</p>{"".join(cards)}</section>')
    return html, samples


def _assemble_page(models, sections, nav):
    return (PAGE.replace("__TITLE__", escape(" vs ".join(models)))
            .replace("__NAV__", "".join(nav))
            .replace("__BODY__", "".join(sections)))


def build_gallery(models, datasets=None, data_root=Path("data"), outputs_dir=Path("outputs"),
                  reports_dir=Path("reports"), manifests_dir=Path("manifests"), n_samples=50, thumb_size=512,
                  alignment="least_square_disparity"):
    """Return the gallery HTML and the number of samples in it."""
    sections, nav, total = [], [], 0
    for dataset in datasets or TASKS:
        html, samples = dataset_section(dataset, models, data_root, outputs_dir, reports_dir,
                                        manifests_dir, n_samples, thumb_size, alignment, live=False)
        if samples:
            sections.append(html)
            nav.append(f'<a href="#{escape(dataset)}">{escape(dataset)}<small>{len(samples)}</small></a>')
            total += len(samples)
    return _assemble_page(models, sections, nav), total


def _img_url(dataset, index, kind, model=None):
    params = {"dataset": dataset, "index": index, "kind": kind}
    if model is not None:
        params["model"] = model
    return "/img?" + urlencode(params)


def _error_svg(error):
    text = escape(f"{type(error).__name__}: {error}")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="400" height="160" viewBox="0 0 400 160">'
            f'<rect width="100%" height="100%" fill="#2b2a27"/>'
            f'<text x="16" y="84" fill="#ecebe6" font-family="system-ui,sans-serif" font-size="13">{text}</text>'
            f'</svg>').encode("utf-8")


class LiveGallery:
    """On-demand gallery: serves lightweight HTML and renders post-processed images lazily per request."""

    def __init__(self, models, datasets=None, data_root=Path("data"), outputs_dir=Path("outputs"),
                 reports_dir=Path("reports"), manifests_dir=Path("manifests"), n_samples=0, thumb_size=512,
                 alignment="least_square_disparity"):
        self.models = list(models)
        self.data_root = Path(data_root)
        self.outputs_dir = Path(outputs_dir)
        self.thumb_size = thumb_size
        self.alignment = alignment
        self.samples_by_dataset = {}
        self.total = 0

        sections, nav = [], []
        for dataset in datasets or TASKS:
            html, samples = dataset_section(dataset, self.models, self.data_root, self.outputs_dir,
                                            Path(reports_dir), Path(manifests_dir), n_samples, thumb_size,
                                            alignment, live=True)
            if samples:
                self.samples_by_dataset[dataset] = samples
                sections.append(html)
                nav.append(f'<a href="#{escape(dataset)}">{escape(dataset)}<small>{len(samples)}</small></a>')
                self.total += len(samples)

        self.page = _assemble_page(self.models, sections, nav).encode("utf-8")
        self._load_depth_target = lru_cache(maxsize=64)(self._depth_target_uncached)
        self._load_seg_masks = lru_cache(maxsize=64)(self._seg_masks_uncached)

    def _depth_target_uncached(self, dataset, index):
        return _depth_target(dataset, self.samples_by_dataset[dataset][index], self.data_root)

    def _seg_masks_uncached(self, dataset, index):
        return segmentation.load_masks(dataset, self.samples_by_dataset[dataset][index], self.data_root)

    def render_image(self, dataset, index, kind, model=None, size=None):
        """Render one requested gallery cell on the fly as JPEG bytes."""
        if dataset not in self.samples_by_dataset:
            raise KeyError(f"Unknown dataset: {dataset}")
        samples = self.samples_by_dataset[dataset]
        if not (0 <= index < len(samples)):
            raise IndexError(f"Sample index out of range: {index}")
        sample = samples[index]
        target_size = self.thumb_size if size is None else max(64, min(size, 2048))
        pred_path = None
        if kind in ("pred", "post"):
            if model not in self.models:
                raise KeyError(f"Unknown model: {model}")
            pred_path = find_prediction(self.outputs_dir / model / dataset, sample)
            if pred_path is None or pred_path.suffix == ".txt":
                raise FileNotFoundError(f"No image prediction for {model}/{dataset}/{sample.id}")
        image = _render_cell(
            dataset, sample, kind, self.data_root, target_size, self.alignment, pred_path,
            depth_target=lambda: self._load_depth_target(dataset, index),
            seg_masks=lambda: self._load_seg_masks(dataset, index),
        )
        return jpeg_bytes(image, target_size)


class _GalleryHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_server(models, datasets=None, data_root=Path("data"), outputs_dir=Path("outputs"),
                reports_dir=Path("reports"), manifests_dir=Path("manifests"), n_samples=0, thumb_size=512,
                alignment="least_square_disparity", host="127.0.0.1", port=8000, _gallery=None):
    """Create a threaded local HTTP server serving the gallery on demand (no files written to disk)."""
    gallery = _gallery or LiveGallery(models, datasets, data_root, outputs_dir, reports_dir, manifests_dir,
                                      n_samples=n_samples, thumb_size=thumb_size, alignment=alignment)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", gallery.page)
                return
            if parsed.path == "/img":
                q = parse_qs(parsed.query)
                try:
                    dataset = q["dataset"][0]
                    index = int(q["index"][0])
                    kind = q["kind"][0]
                    model = q["model"][0] if "model" in q else None
                    size = int(q["size"][0]) if "size" in q else None
                except (KeyError, ValueError):
                    self._send(400, "text/plain; charset=utf-8", b"Bad image query")
                    return
                try:
                    data = gallery.render_image(dataset, index, kind, model=model, size=size)
                except (KeyError, IndexError, FileNotFoundError) as error:
                    self._send(404, "text/plain; charset=utf-8", str(error).encode("utf-8"))
                    return
                except Exception as error:
                    self._send(200, "image/svg+xml; charset=utf-8", _error_svg(error))
                    return
                self._send(200, "image/jpeg", data, cache_control="private, max-age=3600")
                return
            self._send(404, "text/plain; charset=utf-8", b"Not found")

        def _send(self, status, content_type, body, cache_control=None):
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if cache_control:
                    self.send_header("Cache-Control", cache_control)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format, *args):
            pass

    return _GalleryHTTPServer((host, port), Handler), gallery


def serve_gallery(models, datasets=None, data_root=Path("data"), outputs_dir=Path("outputs"),
                  reports_dir=Path("reports"), manifests_dir=Path("manifests"), n_samples=0, thumb_size=512,
                  alignment="least_square_disparity", host="127.0.0.1", port=8000):
    """Run the on-demand gallery server until interrupted."""
    gallery = LiveGallery(models, datasets, data_root, outputs_dir, reports_dir, manifests_dir,
                          n_samples=n_samples, thumb_size=thumb_size, alignment=alignment)
    if not gallery.total:
        raise SystemExit(f"No predictions found for {', '.join(models)} under {outputs_dir}")
    server, _ = make_server(models, datasets, data_root, outputs_dir, reports_dir, manifests_dir,
                            n_samples=n_samples, thumb_size=thumb_size, alignment=alignment,
                            host=host, port=port, _gallery=gallery)
    actual_host, actual_port = server.server_address[:2]
    print(f"Serving {gallery.total} samples across {len(gallery.samples_by_dataset)} datasets "
          f"at http://{actual_host}:{actual_port}/ (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ProbeGen · __TITLE__</title>
<style>
:root { --bg:#f6f6f4; --panel:#fff; --line:#dddcd6; --text:#1c1c1a; --muted:#6b6a64; --accent:#1f5fbf;
        --chip:#eeede8; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#151514; --panel:#1f1f1d; --line:#353431; --text:#ecebe6; --muted:#a09f97; --accent:#8ab4ff;
          --chip:#2b2a27; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
.top { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line);
       padding:10px 16px; display:flex; flex-wrap:wrap; gap:8px 16px; align-items:center; }
.top h1 { font-size:15px; margin:0; font-weight:600; }
nav { display:flex; flex-wrap:wrap; gap:6px; flex:1; }
nav a { color:var(--text); text-decoration:none; background:var(--chip); border-radius:999px;
        padding:2px 10px; white-space:nowrap; }
nav a:hover { color:var(--accent); }
small { color:var(--muted); font-weight:400; margin-left:6px; font-size:12px; }
.tools { display:flex; gap:8px; }
select, input { font:inherit; color:var(--text); background:var(--panel); border:1px solid var(--line);
                border-radius:6px; padding:3px 8px; }
main { max-width:1500px; margin:0 auto; padding:0 16px 48px; }
section { scroll-margin-top:96px; }
h2 { font-size:18px; margin:28px 0 4px; }
.metrics { margin:0 0 6px; display:flex; flex-wrap:wrap; gap:6px 18px; color:var(--muted);
           font-variant-numeric:tabular-nums; }
.legend { margin:0 0 12px; display:flex; flex-wrap:wrap; gap:4px 16px; color:var(--muted); font-size:12px; }
.legend i { display:inline-block; width:11px; height:11px; border-radius:2px; margin-right:5px;
            vertical-align:-1px; border:1px solid var(--line); }
.metric b { color:var(--text); font-weight:600; margin-right:4px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px;
        margin-bottom:12px; }
.card header { display:flex; flex-wrap:wrap; gap:4px 12px; align-items:baseline; margin-bottom:8px; }
code { font:12px ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--muted); overflow-wrap:anywhere; }
.query { font-weight:600; }
.score { font-variant-numeric:tabular-nums; background:var(--chip); border-radius:4px; padding:0 6px;
         white-space:nowrap; }
.row { display:grid; grid-template-columns:repeat(var(--n),minmax(0,1fr)); gap:8px; align-items:start; }
figure { margin:0; min-width:0; min-height:140px; }
figure img { display:block; width:100%; height:auto; border-radius:4px; cursor:zoom-in; background:var(--chip); }
figcaption { display:flex; flex-wrap:wrap; justify-content:space-between; gap:2px 8px; margin-top:4px;
             font-size:12px; color:var(--muted); }
.na { border:1px dashed var(--line); border-radius:4px; padding:16px 10px; color:var(--muted);
      font-size:12px; overflow-wrap:anywhere; white-space:pre-wrap; }
#zoom { position:fixed; inset:0; z-index:10; background:rgba(0,0,0,.88); display:none; cursor:zoom-out;
        align-items:center; justify-content:center; padding:16px; }
#zoom.on { display:flex; }
#zoom img { max-width:100%; max-height:100%; min-width:min(90vw,1100px); object-fit:contain; }
@media (max-width:700px) { .row { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="top">
  <h1>__TITLE__</h1>
  <nav>__NAV__</nav>
  <div class="tools">
    <input id="filter" type="search" placeholder="Filter by id or query">
    <select id="sort" aria-label="Sort samples">
      <option value="order">Manifest order</option>
      <option value="worst">Worst first</option>
      <option value="best">Best first</option>
    </select>
  </div>
</div>
<main>__BODY__</main>
<div id="zoom"><img alt=""></div>
<script>
const zoom = document.getElementById('zoom');
document.addEventListener('click', e => {
  if (e.target.matches('figure img')) { zoom.firstChild.src = e.target.src; zoom.classList.add('on'); }
  else if (zoom.contains(e.target)) zoom.classList.remove('on');
});
document.addEventListener('keydown', e => { if (e.key === 'Escape') zoom.classList.remove('on'); });
document.getElementById('sort').addEventListener('change', e => {
  const mode = e.target.value;
  const key = c => mode === 'order' || c.dataset.bad === '' ? null : +c.dataset.bad;
  for (const section of document.querySelectorAll('section')) {
    const cards = [...section.querySelectorAll('.card')];
    cards.sort((a, b) => {
      const x = key(a), y = key(b);
      if (x === null || y === null || x === y) return (x === null) - (y === null) || a.dataset.order - b.dataset.order;
      return mode === 'worst' ? y - x : x - y;
    });
    section.append(...cards);
  }
});
document.getElementById('filter').addEventListener('input', e => {
  const needle = e.target.value.trim().toLowerCase();
  for (const card of document.querySelectorAll('.card'))
    card.hidden = !!needle && !card.querySelector('header').textContent.toLowerCase().includes(needle);
});
</script>
</body>
</html>
"""
