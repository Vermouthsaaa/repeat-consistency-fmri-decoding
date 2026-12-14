"""Generate one image per held-out stimulus using only its first fMRI response."""
import argparse
import json
import tempfile
from pathlib import Path

import torch

from dataset import Dataset
from prior import BrainPrior, TRAIN_STEPS, sample_prior
from vision import DECODER_ID, ENCODER_ID, ImageEncoder


@torch.inference_mode()
def reconstruct(args, output):
    from diffusers import KandinskyV22Pipeline

    data = Dataset.load(args.data)
    device = args.device
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint["encoder_id"], checkpoint["decoder_id"]) != (ENCODER_ID, DECODER_ID):
        raise ValueError("The checkpoint uses a different image embedding space")
    config = checkpoint["config"]
    if config["voxel_dim"] != data.betas.shape[1]:
        raise ValueError("Voxel dimension differs from the training data")
    ids = checkpoint["split"]["test"]
    if args.limit is not None:
        ids = ids[:args.limit]
    if not ids or any(i not in data.shared or i not in data.rows for i in ids):
        raise ValueError("The prepared data does not contain the checkpoint's held-out IDs")
    if args.shuffle_fmri and len(ids) < 2:
        raise ValueError("The mismatched conditioning control needs >=2 images")
    response_ids = ids[1:] + ids[:1] if args.shuffle_fmri else ids
    model = BrainPrior(**config).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    voxel_mean = checkpoint["voxel_mean"].to(device)
    voxel_scale = checkpoint["voxel_scale"].to(device)
    target_mean = checkpoint["target_mean"].to(device)
    target_scale = checkpoint["target_scale"].to(device)
    dtype = torch.float16 if device == "cuda" else torch.float32

    encoder = ImageEncoder(device)
    negative = encoder.empty_embedding().to(dtype=dtype)
    del encoder
    generator = KandinskyV22Pipeline.from_pretrained(DECODER_ID, torch_dtype=dtype).to(device)
    generator.set_progress_bar_config(disable=True)
    images = output / "images"
    images.mkdir()
    for index, (image_id, response_id) in enumerate(zip(ids, response_ids), start=1):
        rows = [data.rows[response_id][0]]
        voxels = (torch.from_numpy(data.responses(rows)).to(device) - voxel_mean) / voxel_scale
        seed = args.seed + 2 * image_id
        prior_rng = torch.Generator(device=device).manual_seed(seed)
        decoder_rng = torch.Generator(device=device).manual_seed(seed + 1)
        standardized = sample_prior(model, voxels, args.prior_steps, prior_rng)
        image_embedding = (standardized * target_scale + target_mean).to(dtype)
        if not torch.isfinite(image_embedding).all():
            raise RuntimeError(f"Nonfinite sampled image embedding for stimulus {image_id}")
        image = generator(
            image_embeds=image_embedding, negative_image_embeds=negative,
            height=512, width=512, num_inference_steps=args.decoder_steps,
            guidance_scale=4.0, generator=decoder_rng,
        ).images[0]
        image.save(images / f"{image_id}.png")
        print(f"Reconstructed {index}/{len(ids)}", flush=True)

    metadata = {"ids": ids, "response_ids": response_ids, "seed": args.seed,
                "prior_steps": args.prior_steps, "decoder_steps": args.decoder_steps,
                "device": device, "encoder_id": ENCODER_ID, "decoder_id": DECODER_ID,
                "training_seed": checkpoint["seed"], "checkpoint_epoch": checkpoint["epoch"],
                "consistency_weight": checkpoint["consistency_weight"]}
    (output / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--prior-steps", type=int, default=50)
    parser.add_argument("--decoder-steps", type=int, default=50)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shuffle-fmri", action="store_true")
    args = parser.parse_args()
    if (not 1 <= args.prior_steps <= TRAIN_STEPS or args.decoder_steps < 1
            or args.seed < 0 or (args.limit is not None and args.limit < 1)):
        parser.error("Invalid number of diffusion steps, seed, or image limit")
    if args.output.exists():
        parser.error("--output must be a new directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fmri-reconstruct-", dir=args.output.parent) as staging:
        result = Path(staging) / "result"
        result.mkdir()
        reconstruct(args, result)
        result.rename(args.output)


if __name__ == "__main__":
    main()
