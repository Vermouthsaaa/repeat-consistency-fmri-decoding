"""Score held-out reconstructions and export a paired comparison and image grid."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn.functional import conv2d, cosine_similarity

from dataset import Dataset
from vision import DECODER_ID, ENCODER_ID, ImageEncoder

METRICS = ("clip_cosine", "psnr", "ssim")
SHARED_SETTINGS = ("ids", "seed", "training_seed", "prior_steps", "decoder_steps",
                   "device", "encoder_id", "decoder_id")
GAUSSIAN = torch.exp(-torch.arange(-5, 6, dtype=torch.float64).square() / (2 * 1.5**2))
GAUSSIAN /= GAUSSIAN.sum()


def read_generation(directory):
    return json.loads((directory / "generation.json").read_text(encoding="utf-8"))


def matched_ids(methods):
    entries = {name: read_generation(directory) for name, directory in methods.items()}
    baseline = entries["baseline"]
    ids = baseline["ids"]
    if (len(ids) < 2 or len(set(ids)) != len(ids)
            or (baseline["encoder_id"], baseline["decoder_id"]) != (ENCODER_ID, DECODER_ID)):
        raise ValueError("Expected >=2 unique test IDs and the configured decoder/encoder")
    for name, entry in entries.items():
        if any(entry[key] != baseline[key] for key in SHARED_SETTINGS):
            raise ValueError(f"{name}: generation parameters or held-out IDs differ")
        expected = ids[1:] + ids[:1] if name == "mismatched" else ids
        if entry["response_ids"] != expected:
            raise ValueError(f"{name}: unexpected fMRI-to-stimulus assignment")
    if (baseline["consistency_weight"] != 0 or entries["repeat_consistent"]["consistency_weight"] <= 0
            or ("mismatched" in entries and any(
                entries["mismatched"][key] != baseline[key]
                for key in ("consistency_weight", "checkpoint_epoch")
            ))):
        raise ValueError("Expected matched consistency, baseline, and optional shuffled baseline runs")
    return ids


def resized_rgb(image):
    return image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)


def pixel_psnr(target, prediction):
    x = np.asarray(resized_rgb(target), dtype=np.float32) / 255
    y = np.asarray(resized_rgb(prediction), dtype=np.float32) / 255
    mse = np.square(x - y).mean()
    return float(-10 * np.log10(max(float(mse), 1e-12)))


def pixel_ssim(target, prediction):
    """Mean grayscale SSIM over valid 11x11 Gaussian windows at 224x224."""
    luminance = np.stack([np.asarray(resized_rgb(image).convert("L"))
                          for image in (target, prediction)])
    x, y = torch.from_numpy(luminance).to(torch.float64) / 255
    moments = torch.stack((x, y, x.square(), y.square(), x * y))[:, None]
    horizontal = conv2d(moments, GAUSSIAN.view(1, 1, 1, -1))
    ux, uy, ex2, ey2, exy = conv2d(horizontal, GAUSSIAN.view(1, 1, -1, 1))[:, 0]
    vx = (ex2 - ux.square()).clamp_min(0)
    vy = (ey2 - uy.square()).clamp_min(0)
    covariance = exy - ux * uy
    c1, c2 = 0.01**2, 0.03**2
    similarity = ((2 * ux * uy + c1) * (2 * covariance + c2)
                  / ((ux.square() + uy.square() + c1) * (vx + vy + c2)))
    return float(similarity.mean())


def paired_interval(differences, seed):
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(differences), size=(2000, len(differences)))
    return np.quantile(differences[draws].mean(axis=1), [0.025, 0.975]).tolist()


def generated(directory, image_id):
    with Image.open(directory / "images" / f"{image_id}.png") as image:
        return image.convert("RGB")


def save_grid(data, methods, ids, output, id_prefix="NSD", label_font=None):
    size, top = 128, 28
    entries = {"Target": None, "Baseline": methods["baseline"],
               "Repeat consistency": methods["repeat_consistent"]}
    if "mismatched" in methods:
        entries["Mismatched"] = methods["mismatched"]
    label_width = 128 if label_font is None else int(max(label_font.getlength(s) for s in entries)) + 20
    pitch = size + 3
    canvas = Image.new("RGB", (label_width + len(ids) * pitch - 3,
                               top + len(entries) * pitch - 3), "white")
    draw = ImageDraw.Draw(canvas)
    for col, image_id in enumerate(ids):
        draw.text((label_width + col * pitch + size / 2, 4), f"{id_prefix} {image_id}",
                  fill="black", font=label_font, anchor="mt")
    for row, (name, directory) in enumerate(entries.items()):
        y = top + row * pitch
        draw.text((6, y + size / 2), name, fill="black", font=label_font, anchor="lm")
        for col, image_id in enumerate(ids):
            image = data.image(image_id) if directory is None else generated(directory, image_id)
            thumb = image.resize((size, size), Image.Resampling.BICUBIC)
            canvas.paste(thumb, (label_width + col * pitch, y))
    canvas.save(output)


@torch.inference_mode()
def evaluate(args, output):
    methods = {"baseline": args.baseline, "repeat_consistent": args.consistent}
    if args.mismatched is not None:
        methods["mismatched"] = args.mismatched
    ids = matched_ids(methods)
    data = Dataset.load(args.data)
    if any(image_id not in data.shared or image_id not in data.image_rows for image_id in ids):
        raise ValueError("Evaluation IDs are missing or outside the shared-image split")
    encoder = ImageEncoder(args.device)
    scores = {method: [] for method in methods}
    for start in range(0, len(ids), args.batch_size):
        batch_ids = ids[start:start + args.batch_size]
        targets = [data.image(i) for i in batch_ids]
        references = encoder(targets)
        for name, directory in methods.items():
            predictions = [generated(directory, i) for i in batch_ids]
            semantic = cosine_similarity(encoder(predictions), references, dim=-1).cpu().tolist()
            scores[name].extend((score, pixel_psnr(x, y), pixel_ssim(x, y))
                                for score, x, y in zip(semantic, targets, predictions))

    with (output / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["nsd_id", "method", *METRICS])
        for method, values in scores.items():
            for image_id, pair in zip(ids, values):
                writer.writerow([image_id, method, *pair])
    arrays = {method: np.asarray(values) for method, values in scores.items()}
    primary = arrays["repeat_consistent"][:, 0] - arrays["baseline"][:, 0]
    summary = {
        "test_count": len(ids),
        "means": {method: dict(zip(METRICS, values.mean(0).tolist()))
                  for method, values in arrays.items()},
        "primary": {
            "metric": METRICS[0], "contrast": "repeat_consistent - baseline",
            "mean_difference": float(primary.mean()),
            "paired_bootstrap_95_ci": paired_interval(primary, args.seed),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_grid(data, methods, ids[:6], output / "examples.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baseline", "consistent", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mismatched", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.batch_size < 1 or args.seed < 0:
        parser.error("Expected a positive batch size and a nonnegative seed")
    if args.output.exists():
        parser.error("--output must be a new directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fmri-evaluate-", dir=args.output.parent) as staging:
        result = Path(staging) / "result"
        result.mkdir()
        evaluate(args, result)
        result.rename(args.output)


if __name__ == "__main__":
    main()
