"""Memory-mapped NSD arrays and stimulus-disjoint single-subject splits."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Dataset:
    betas: np.ndarray
    images: np.ndarray
    rows: dict
    image_rows: dict
    shared: set

    @classmethod
    def load(cls, directory: Path):
        def load_array(name):
            return np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)

        betas = load_array("betas")
        trial_ids = load_array("trial_ids")
        images = load_array("images")
        image_ids = load_array("image_ids")
        shared_ids = load_array("shared_ids")
        for ids in (trial_ids, image_ids, shared_ids):
            if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
                raise ValueError("All ID arrays must be nonnegative integer vectors")
        if betas.ndim != 2 or not betas.shape[1] or len(betas) != len(trial_ids):
            raise ValueError("betas.npy must have one feature row per trial ID")
        if (images.ndim != 4 or images.shape[-1] != 3 or len(images) != len(image_ids)
                or images.dtype != np.uint8 or min(images.shape[1:3]) < 1):
            raise ValueError("images.npy must be a uint8 RGB array with one row per image ID")
        rows = {}
        for row, image_id in enumerate(trial_ids):
            rows.setdefault(int(image_id), []).append(row)
        image_rows = {int(image_id): row for row, image_id in enumerate(image_ids)}
        if len(image_rows) != len(image_ids) or not rows.keys() <= image_rows.keys():
            raise ValueError("Image IDs must be unique and cover all trial IDs")
        return cls(betas, images, rows, image_rows, set(shared_ids.tolist()))

    def splits(self, seed: int, train_limit: int, validation_limit: int) -> dict:
        private = sorted(i for i in self.rows.keys() - self.shared if len(self.rows[i]) >= 2)
        shuffled = np.random.default_rng(seed).permutation(private).tolist()
        validation = shuffled[:validation_limit]
        train = shuffled[validation_limit:validation_limit + train_limit]
        test = sorted(self.rows.keys() & self.shared)
        if len(train) < 2 or not validation or not test:
            raise ValueError("Need two train IDs, one validation ID, and one held-out test ID. "
                             "Train/validation IDs require two repeats; reduce the requested limits "
                             "or provide more sessions.")
        return {"train": train, "validation": validation, "test": test}

    def pairs(self, ids, rng=None):
        if rng is None:
            return np.array([self.rows[i][:2] for i in ids])
        return np.array([rng.choice(self.rows[i], size=2, replace=False) for i in ids])

    def responses(self, rows):
        response = np.asarray(self.betas[rows], dtype=np.float32)
        if not np.all(np.isfinite(response)):
            raise ValueError("Nonfinite data in selected beta rows")
        return response

    def voxel_stats(self, ids):
        rows = [row for i in ids for row in self.rows[i]]
        total = np.zeros(self.betas.shape[1], dtype=np.float64)
        squares = np.zeros_like(total)
        for start in range(0, len(rows), 128):
            batch = self.responses(rows[start:start + 128]).astype(np.float64)
            total += batch.sum(0)
            squares += np.square(batch).sum(0)
        mean = total / len(rows)
        scale = np.sqrt(np.maximum(squares / len(rows) - np.square(mean), 0.0))
        scale[scale < 1e-6] = 1.0
        return mean.astype(np.float32), scale.astype(np.float32)

    def image(self, image_id):
        return Image.fromarray(self.images[self.image_rows[image_id]])
