"""Fit matched fMRI diffusion priors with and without repeat consistency."""
import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from dataset import Dataset
from prior import BrainPrior, paired_objective, scheduler_config
from vision import DECODER_ID, ENCODER_ID, ImageEncoder


def target_embeddings(encoder, data, ids, batch_size):
    result = []
    for start in range(0, len(ids), batch_size):
        images = [data.image(i) for i in ids[start:start + batch_size]]
        result.append(encoder(images).cpu())
    return torch.cat(result)


def batches(order, batch_size):
    for start in range(0, len(order), batch_size):
        yield order[start:start + batch_size]


def batch_responses(data, rows, mean, scale, device):
    return torch.from_numpy((data.responses(rows) - mean) / scale).to(device)


def fit_variant(args, data, split, train_targets, val_targets, stats, config, weight, path,
                image_components):
    from diffusers import DDPMScheduler

    torch.manual_seed(args.seed)
    device = args.device
    rng = np.random.default_rng(args.seed)
    noise_rng = torch.Generator(device=device).manual_seed(args.seed + 17)
    model = BrainPrior(**config).to(device)
    scheduler = DDPMScheduler(**scheduler_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    mean, scale, target_mean, target_scale = stats
    train_ids = split["train"]
    validation_ids = split["validation"]
    val_pairs = data.pairs(validation_ids)
    best_loss = math.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        train_pairs = data.pairs(train_ids, rng)
        for rows in batches(rng.permutation(len(train_ids)), args.batch_size):
            responses = batch_responses(data, train_pairs[rows], mean, scale, device)
            targets = train_targets[rows].to(device)
            diffusion, consistency = paired_objective(model, scheduler, responses, targets, noise_rng)
            loss = diffusion + weight * consistency
            if not loss.isfinite():
                raise RuntimeError(f"Nonfinite objective in {path.name} at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            running_loss += loss.item() * len(rows)

        model.eval()
        val_rng = torch.Generator(device=device).manual_seed(args.seed + 41)
        val_loss = 0.0
        with torch.no_grad():
            for rows in batches(np.arange(len(validation_ids)), args.batch_size):
                responses = batch_responses(data, val_pairs[rows], mean, scale, device)
                diffusion, _ = paired_objective(model, scheduler, responses, val_targets[rows].to(device),
                                                val_rng)
                val_loss += diffusion.item() * len(rows) / len(validation_ids)
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Nonfinite validation objective in {path.name} at epoch {epoch}")
        history.append({"epoch": epoch, "training_objective": running_loss / len(train_ids),
                        "validation_noise_mse": val_loss})
        print(f"{path.stem} epoch {epoch:02d}: validation noise MSE={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "config": config, **image_components,
                "split": split, "epoch": epoch, "seed": args.seed, "consistency_weight": weight,
                "voxel_mean": torch.from_numpy(mean), "voxel_scale": torch.from_numpy(scale),
                "target_mean": target_mean, "target_scale": target_scale,
            }, path)
    path.with_suffix(".json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def train(args, output):
    data = Dataset.load(args.data)
    split = data.splits(args.seed, args.train_limit, args.validation_limit)
    encoder = ImageEncoder(args.device)
    # Clone outside inference_mode so targets may be saved by autograd as constants.
    train_targets = target_embeddings(encoder, data, split["train"], args.batch_size).clone()
    val_targets = target_embeddings(encoder, data, split["validation"], args.batch_size).clone()
    del encoder
    fit_priors(args, data, split, train_targets, val_targets, output,
               {"encoder_id": ENCODER_ID, "decoder_id": DECODER_ID})


def fit_priors(args, data, split, train_targets, val_targets, output, image_components, variants=None):
    voxel_mean, voxel_scale = data.voxel_stats(split["train"])
    target_mean = train_targets.mean(0)
    target_scale = train_targets.std(0, unbiased=False).clamp_min(1e-4)
    train_targets = (train_targets - target_mean) / target_scale
    val_targets = (val_targets - target_mean) / target_scale
    config = {"voxel_dim": len(voxel_mean), "image_dim": train_targets.shape[-1],
              "hidden": args.hidden}
    stats = voxel_mean, voxel_scale, target_mean, target_scale
    if variants is None:
        variants = (("baseline", 0.0), ("repeat_consistent", args.consistency_weight))
    for name, weight in variants:
        fit_variant(args, data, split, train_targets, val_targets, stats, config,
                    weight, output / f"{name}.pt", image_components)
    (output / "splits.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--consistency-weight", type=float, default=0.1)
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--validation-limit", type=int, default=400)
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size, args.hidden, args.validation_limit) < 1
            or args.train_limit < 2 or args.seed < 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.consistency_weight) or args.consistency_weight <= 0):
        parser.error("Use positive training settings, train limit >=2, and a nonnegative seed")
    if args.output.exists():
        parser.error("--output must be a new directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fmri-train-", dir=args.output.parent) as staging:
        result = Path(staging) / "result"
        result.mkdir()
        train(args, result)
        result.rename(args.output)


if __name__ == "__main__":
    main()
