"""Generate simulated responses, train matched priors, and evaluate held-out images."""
import argparse
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageFont

from dataset import Dataset
from evaluate import paired_interval, pixel_psnr, pixel_ssim, save_grid
from prior import BrainPrior, sample_prior
from simulation_report import write_results
from train import fit_priors

FEATURE_NAMES = ('center_x', 'center_y', 'angle', 'length', 'width', 'red', 'green', 'blue')
IMAGE_COMPONENTS = {'encoder_id': 'simulated_shape_parameters', 'decoder_id': 'fixed_shape_renderer'}
METHOD_NAMES = ('baseline', 'repeat_consistent', 'mismatched')
METRICS = ('psnr_db', 'ssim', 'foreground_iou', 'parameter_mae')
BACKGROUND = np.array([0.07, 0.10, 0.16])


def render_shape(features):
    """Render a softly shaded ellipse from eight parameters in [-1, 1]."""
    x, y, angle, length, width, red, green, blue = np.clip(features, -1, 1)
    axis = np.linspace(-1, 1, 64)
    xx, yy = np.meshgrid(axis - 0.45 * x, axis - 0.45 * y)
    radians = np.pi * angle / 2
    long_axis = (xx * np.cos(radians) + yy * np.sin(radians)) / (0.36 + 0.08 * length)
    short_axis = (-xx * np.sin(radians) + yy * np.cos(radians)) / (0.16 + 0.06 * width)
    distance = np.hypot(long_axis, short_axis)
    alpha = np.clip((1 - distance) * 6 + 0.5, 0, 1)[..., None]
    tint = np.array([red, green, blue]) * 0.27 + 0.64
    shading = np.clip(0.90 - 0.14 * long_axis - 0.10 * short_axis, 0.65, 1)
    pixels = alpha * shading[..., None] * tint + (1 - alpha) * BACKGROUND
    return np.rint(pixels * 255).astype(np.uint8)


def foreground_iou(target, prediction):
    """Overlap of foreground pixels against the simulator's fixed RGB background."""
    background = np.rint(BACKGROUND * 255).astype(np.int16)
    x, y = (np.max(np.abs(np.asarray(image, dtype=np.int16) - background), axis=-1) >= 32
            for image in (target, prediction))
    union = np.count_nonzero(x | y)
    return np.count_nonzero(x & y) / union if union else 1.0


def sample_responses(settings):
    rng = np.random.default_rng(settings['data_seed'])
    count = settings['train_count'] + settings['validation_count'] + settings['test_count']
    repeats, voxels = settings['repeats'], settings['voxel_count']
    latent = rng.uniform(-1, 1, (count, len(FEATURE_NAMES))).astype(np.float32)
    projection = rng.normal(size=(len(FEATURE_NAMES), voxels)) / np.sqrt(len(FEATURE_NAMES))
    nuisance_projection = rng.normal(size=(12, voxels)) / np.sqrt(12)
    nuisance = rng.normal(0, settings['nuisance_sd'], (count, repeats, 12)) @ nuisance_projection
    errors = rng.normal(0, settings['voxel_noise_sd'], (count, repeats, voxels))
    signal = latent @ projection
    return latent, signal, nuisance, errors


def generate_data(directory, settings):
    directory.mkdir()
    latent, signal, nuisance, errors = sample_responses(settings)
    betas = signal[:, None, :] + nuisance + errors
    _, repeats, voxels = betas.shape
    ids = np.arange(len(latent))
    arrays = {
        'betas': betas.reshape(-1, voxels).astype(np.float32),
        'trial_ids': np.repeat(ids, repeats),
        'images': np.stack([render_shape(features) for features in latent]),
        'image_ids': ids,
        'shared_ids': ids[-settings['test_count']:],
        'shape_parameters': latent,
    }
    for name, values in arrays.items():
        np.save(directory / f'{name}.npy', values, allow_pickle=False)
    return latent


@torch.inference_mode()
def reconstruct_and_score(directory, data, latent, checkpoint_path, method, settings):
    image_dir = directory / 'images'
    image_dir.mkdir(parents=True)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = BrainPrior(**checkpoint['config']).eval()
    model.load_state_dict(checkpoint['model'])
    ids = checkpoint['split']['test']
    sources = ids[1:] + ids[:1] if method == 'mismatched' else ids
    results = []
    for image_id, source_id in zip(ids, sources):
        row = data.rows[source_id][0]
        response = torch.from_numpy(data.responses([row]))
        voxels = (response - checkpoint['voxel_mean']) / checkpoint['voxel_scale']
        seed = settings['generation_seed'] + 2 * image_id
        generator = torch.Generator().manual_seed(seed)
        sample = sample_prior(model, voxels, settings['prior_steps'], generator)
        features = sample * checkpoint['target_scale'] + checkpoint['target_mean']
        if not torch.isfinite(features).all():
            raise RuntimeError(f'Nonfinite sampled parameters for {method}, stimulus {image_id}')
        features = np.clip(features.numpy()[0], -1, 1)
        image = Image.fromarray(render_shape(features))
        image.save(image_dir / f'{image_id}.png')
        target = data.image(image_id)
        psnr = pixel_psnr(target, image)
        error = float(np.abs(features - latent[image_id]).mean())
        results.append((image_id, source_id, row, seed, method, psnr,
                        pixel_ssim(target, image), foreground_iou(target, image), error))
    return results, checkpoint['epoch']


def run(output, seed, quick):
    torch.set_num_threads(1)
    settings = {
        'dataset': 'simulated', 'data_seed': seed, 'training_seed': seed + 1,
        'generation_seed': seed + 2, 'bootstrap_seed': seed + 3,
        'train_count': 48 if quick else 960, 'validation_count': 16 if quick else 160,
        'test_count': 12 if quick else 160, 'repeats': 3, 'voxel_count': 96,
        'feature_names': FEATURE_NAMES, 'nuisance_sd': 0.38, 'voxel_noise_sd': 0.20,
        'epochs': 2 if quick else 80, 'hidden': 128, 'batch_size': 64,
        'learning_rate': 0.001, 'consistency_weight': 0.1, 'prior_steps': 8 if quick else 50,
        'torch_version': str(torch.__version__), 'numpy_version': np.__version__,
    }
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    data_dir = output / 'data'
    latent = generate_data(data_dir, settings)
    data = Dataset.load(data_dir)
    args = SimpleNamespace(device='cpu', seed=settings['training_seed'], epochs=settings['epochs'],
                           hidden=settings['hidden'], batch_size=settings['batch_size'],
                           learning_rate=settings['learning_rate'],
                           consistency_weight=settings['consistency_weight'])
    split = data.splits(args.seed, settings['train_count'], settings['validation_count'])
    train_dir = output / 'train'
    train_dir.mkdir()
    fit_priors(args, data, split, torch.from_numpy(latent[split['train']]),
               torch.from_numpy(latent[split['validation']]), train_dir, IMAGE_COMPONENTS)

    evaluation = output / 'evaluation'
    evaluation.mkdir()
    methods = {name: output / name for name in METHOD_NAMES}
    results, best_epochs = {}, {}
    for name, directory in methods.items():
        trained = 'baseline' if name == 'mismatched' else name
        results[name], best_epochs[name] = reconstruct_and_score(
            directory, data, latent, train_dir / f'{trained}.pt', name, settings)
    with (evaluation / 'per_image.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('stimulus_id', 'response_stimulus_id', 'response_row', 'generation_seed',
                         'method', *METRICS))
        for rows in results.values():
            writer.writerows(rows)
    values = {name: np.array([row[-len(METRICS):] for row in rows]) for name, rows in results.items()}
    comparisons = {}
    for metric, differences in zip(METRICS, (values['repeat_consistent'] - values['baseline']).T):
        comparisons[metric] = {
            'metric': metric, 'contrast': 'repeat_consistent - baseline',
            'mean_difference': float(differences.mean()),
            'paired_bootstrap_95_ci': paired_interval(differences, settings['bootstrap_seed']),
        }
    summary = {
        'dataset': 'simulated', 'test_count': len(split['test']),
        'means': {name: dict(zip(METRICS, rows.mean(axis=0).tolist()))
                  for name, rows in values.items()},
        'checkpoint_epochs': best_epochs,
        'primary': comparisons['psnr_db'],
        'secondary': {metric: comparisons[metric] for metric in METRICS[1:]},
    }
    (evaluation / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    save_grid(data, methods, split['test'][:6], evaluation / 'reconstructions.png',
              id_prefix='Sim.', label_font=ImageFont.load_default(size=16))
    write_results(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory for the run')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--quick', action='store_true', help='Use a small smoke-test dataset')
    args = parser.parse_args()
    if args.seed < 0 or args.output.exists():
        parser.error('Use a nonnegative seed and a new output directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fmri-simulation-', dir=args.output.parent) as temporary:
        result = Path(temporary) / 'result'
        result.mkdir()
        run(result, args.seed, args.quick)
        result.rename(args.output)


if __name__ == '__main__':
    main()
