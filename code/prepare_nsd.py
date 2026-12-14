"""Convert local NSD-core volumes and stimuli to memory-mapped project arrays."""
import argparse
import gzip
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

TRIALS_PER_SESSION = 750


def design_ids(design, subject):
    ordering = np.asarray(design["masterordering"], dtype=np.int64).ravel() - 1
    subject_images = np.asarray(design["subjectim"], dtype=np.int64)
    shared = np.asarray(design["sharedix"], dtype=np.int64).ravel() - 1
    if (subject_images.shape != (8, 10000) or ordering.shape != (30000,)
            or shared.shape != (1000,) or np.any(ordering < 0) or np.any(ordering >= 10000)
            or np.any(shared < 0)):
        raise ValueError("Expected native MATLAB indices from the NSD-core experimental design")
    trial_ids = subject_images[subject - 1, ordering] - 1
    if np.any(trial_ids < 0) or not np.array_equal(
        np.sort(subject_images[subject - 1, :1000] - 1), np.sort(shared)
    ):
        raise ValueError("The selected subject's shared images disagree with the design")
    return trial_ids, shared


def extract_session(path, temporary, mask_image, mask, destination, nib):
    # Decompress once. Reading many slices directly from gzip can repeatedly seek.
    with gzip.open(path, "rb") as source, temporary.open("wb") as expanded:
        shutil.copyfileobj(source, expanded)
    try:
        image = nib.load(temporary)
        if image.shape != (*mask.shape, TRIALS_PER_SESSION):
            raise ValueError(f"{path}: unexpected beta volume shape {image.shape}")
        if not np.allclose(image.affine, mask_image.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{path}: ROI and beta volumes do not share a spatial grid")
        proxy = image.dataobj
        if not np.issubdtype(image.get_data_dtype(), np.signedinteger) or (
            proxy.slope != 1 or proxy.inter != 0
        ):
            raise ValueError(f"{path}: expected unscaled signed integer NSD betas")
        for start in range(0, TRIALS_PER_SESSION, 16):
            stop = min(start + 16, TRIALS_PER_SESSION)
            block = np.asarray(proxy[..., start:stop])[mask, :].T
            destination[start:stop] = block.astype(np.float32) / 300
    finally:
        temporary.unlink()


def convert(args, output):
    import h5py
    import nibabel as nib
    from scipy.io import loadmat

    trial_ids, shared = design_ids(loadmat(args.design), args.subject)
    session_paths = [args.betas_dir / f"betas_session{session:02d}.nii.gz"
                     for session in range(1, args.sessions + 1)]
    missing = [str(path) for path in session_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required consecutive beta sessions: " + ", ".join(missing))
    trial_ids = trial_ids[:args.sessions * TRIALS_PER_SESSION]
    image_ids = np.unique(trial_ids)

    mask_image = nib.load(args.mask)
    mask = mask_image.get_fdata(dtype=np.float32) > 0
    if mask.ndim != 3 or not np.any(mask):
        raise ValueError("Expected a nonempty 3D nsdgeneral ROI mask")
    with h5py.File(args.stimuli, "r") as handle:
        images = handle["imgBrick"]
        if (images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8
                or image_ids[-1] >= len(images)):
            raise ValueError("Expected NSD imgBrick HDF5 array shaped as (image, H, W, RGB)")
        resized = np.lib.format.open_memmap(output / "images.npy", mode="w+", dtype=np.uint8,
                                           shape=(len(image_ids), 224, 224, 3))
        for row, image_id in enumerate(image_ids):
            image = Image.fromarray(images[image_id])
            resized[row] = np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC))
        resized.flush()

    betas = np.lib.format.open_memmap(output / "betas.npy", mode="w+", dtype=np.float32,
                                     shape=(len(trial_ids), int(mask.sum())))
    for index, path in enumerate(session_paths):
        print(f"Extracting {path.name}", flush=True)
        start = index * TRIALS_PER_SESSION
        extract_session(path, output / "session.nii", mask_image, mask,
                        betas[start:start + TRIALS_PER_SESSION], nib)
    betas.flush()
    np.save(output / "trial_ids.npy", trial_ids, allow_pickle=False)
    np.save(output / "image_ids.npy", image_ids, allow_pickle=False)
    np.save(output / "shared_ids.npy", shared, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--sessions", type=int, required=True, choices=range(1, 41),
                        help="Number of consecutive sessions starting at session 01")
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--stimuli", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--betas-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nsd-", dir=args.output.parent) as staging:
        prepared = Path(staging) / "prepared"
        prepared.mkdir()
        convert(args, prepared)
        prepared.rename(args.output)
    print(f"Wrote prepared NSD arrays to {args.output}")


if __name__ == "__main__":
    main()
