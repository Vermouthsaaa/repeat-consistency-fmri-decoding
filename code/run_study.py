"""Run the multi-seed controls and ablations for the simulated reconstruction study."""
import argparse
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from dataset import Dataset
from evaluate import paired_interval, pixel_psnr, pixel_ssim
from prior import BrainPrior, sample_prior
from run_simulation import IMAGE_COMPONENTS, METRICS, foreground_iou, render_shape, sample_responses
from study_report import failure_grid, write_study_report
from train import fit_priors

VARIANTS = (('diffusion_0', 0.0), ('diffusion_01', 0.1), ('diffusion_05', 0.5))
NOISE_LEVELS = (0.5, 1.0, 2.0)
TRAINING_SEEDS = (2027, 2028, 2029)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)


def fit_ridge(data, targets, split):
    train_ids, validation_ids = split['train'], split['validation']
    rows = [row for image_id in train_ids for row in data.rows[image_id]]
    repeats = [len(data.rows[image_id]) for image_id in train_ids]
    mean, scale = data.voxel_stats(train_ids)
    x = ((data.responses(rows) - mean) / scale).astype(np.float64)
    y = np.repeat(targets[train_ids], repeats, axis=0).astype(np.float64)
    y_mean = y.mean(axis=0)
    val = (data.responses([data.rows[i][0] for i in validation_ids]) - mean) / scale
    gram, rhs = x.T @ x, x.T @ (y - y_mean)
    candidates = {alpha: np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), rhs)
                  for alpha in RIDGE_ALPHAS}
    alpha = min(candidates, key=lambda a: np.abs(val @ candidates[a] + y_mean
                                               - targets[validation_ids]).mean())
    return (mean, scale, candidates[alpha], y_mean), alpha


@torch.inference_mode()
def diffusion_predictions(model, checkpoint, responses, steps, seed):
    x = (torch.from_numpy(responses) - checkpoint['voxel_mean']) / checkpoint['voxel_scale']
    batches = []
    for start in range(0, len(x), 32):
        rng = torch.Generator().manual_seed(seed + start)
        batches.append(sample_prior(model, x[start:start + 32], steps, rng))
    code = torch.cat(batches) * checkpoint['target_scale'] + checkpoint['target_mean']
    if not torch.isfinite(code).all():
        raise RuntimeError('Nonfinite predicted image parameters')
    return np.clip(code.numpy(), -1.0, 1.0)


@torch.inference_mode()
def alignment(model, checkpoint, repeats):
    x = (torch.from_numpy(repeats) - checkpoint['voxel_mean']) / checkpoint['voxel_scale']
    contexts = model.condition(x)
    first, second = contexts[:, 0], contexts[:, 1]
    within = torch.nn.functional.cosine_similarity(first, second)
    across = torch.nn.functional.cosine_similarity(first, second.roll(-1, dims=0))
    return within.numpy(), across.numpy()


def score_codes(codes, targets, images):
    results = []
    for code, label, target_image in zip(codes, targets, images):
        prediction = Image.fromarray(render_shape(code))
        results.append((pixel_psnr(target_image, prediction), pixel_ssim(target_image, prediction),
                        foreground_iou(target_image, prediction), float(np.abs(code - label).mean())))
    return np.asarray(results)


def summarize(scores, contexts, bootstrap_seed):
    means = {}
    for (name, noise, trials), runs in scores.items():
        values = np.stack(list(runs.values()))
        by_seed = values.mean(axis=1)
        means[(name, noise, trials)] = {
            'method': name, 'noise': noise, 'trials': trials,
            'means': dict(zip(METRICS, by_seed.mean(axis=0).tolist())),
            'training_seed_sd_psnr': float(by_seed[:, 0].std(ddof=1)) if len(by_seed) > 1 else None,
        }

    def compare(left, right, label):
        a = np.stack(list(scores[left].values())).mean(axis=0)
        b = np.stack(list(scores[right].values())).mean(axis=0)
        differences = a - b
        return {'contrast': label, 'metrics': {
            metric: {'mean': float(diff.mean()), 'ci95': paired_interval(diff, bootstrap_seed)}
            for metric, diff in zip(METRICS, differences.T)}}

    contrasts = []
    for noise in NOISE_LEVELS:
        for method in ('diffusion_01', 'diffusion_05', 'ridge'):
            contrasts.append(compare((method, noise, 1), ('diffusion_0', noise, 1),
                                     f'{method} minus diffusion_0 at noise {noise:g}'))
    for method in ('diffusion_0', 'diffusion_01', 'ridge'):
        contrasts.append(compare((method, 1.0, 3), (method, 1.0, 1), f'{method}: three minus one trial'))
    diagnostics = {}
    for method, runs in contexts.items():
        within, across = np.stack(list(runs.values())).mean(axis=0)
        diagnostics[method] = {'within': float(within.mean()), 'across': float(across.mean()),
                               'gap': float((within - across).mean())}
    return {'conditions': list(means.values()), 'contrasts': contrasts, 'alignment': diagnostics}


def run(anchor, output):
    torch.set_num_threads(1)
    settings = json.loads((anchor / 'settings.json').read_text())
    data = Dataset.load(anchor / 'data')
    labels, signal, nuisance, errors = sample_responses(settings)
    experiment_labels = np.load(anchor / 'data/shape_parameters.npy', allow_pickle=False)
    nominal = (signal[:, None, :] + nuisance + errors).astype(np.float32)
    if not np.array_equal(labels, experiment_labels) or not np.array_equal(nominal.reshape(data.betas.shape), data.betas):
        raise ValueError('Reference arrays do not match the recorded simulator settings')
    split = json.loads((anchor / 'train/splits.json').read_text())
    ids = split['test']
    target_images = [data.image(i) for i in ids]
    first_responses = {(noise, 1): (signal[ids] + noise * (nuisance[ids, 0] + errors[ids, 0])).astype(np.float32)
                       for noise in NOISE_LEVELS}
    responses = {**first_responses, (1.0, settings['repeats']): nominal[ids].mean(axis=1)}
    ridge, ridge_alpha = fit_ridge(data, labels, split)
    mean, scale, weights, bias = ridge
    scores, diagnostics, representative = {}, {method: {} for method, _ in VARIANTS}, {}
    metadata = {'dataset': 'simulated', 'training_seeds': TRAINING_SEEDS, 'test_ids': ids,
                'test_noise_multipliers': NOISE_LEVELS, 'variants': dict(VARIANTS),
                'ridge_candidates': RIDGE_ALPHAS, 'ridge_selected_alpha': ridge_alpha,
                'generation_seed': settings['generation_seed'], 'source_settings': settings}
    (output / 'settings.json').write_text(json.dumps(metadata, indent=2) + '\n')

    def record(method, condition, seed, codes):
        scores.setdefault((method, *condition), {})[seed] = score_codes(codes, labels[ids], target_images)
        if condition == (1.0, 1) and seed in (None, TRAINING_SEEDS[0]):
            representative[method] = codes

    for condition, x in responses.items():
        record('ridge', condition, None, np.clip((x - mean) / scale @ weights + bias, -1, 1))
    for seed in TRAINING_SEEDS:
        train_dir = output / 'train' / str(seed)
        train_dir.mkdir(parents=True)
        args = SimpleNamespace(device='cpu', seed=seed, epochs=settings['epochs'],
                               hidden=settings['hidden'], batch_size=settings['batch_size'],
                               learning_rate=settings['learning_rate'])
        fit_priors(args, data, split, torch.from_numpy(labels[split['train']]),
                   torch.from_numpy(labels[split['validation']]), train_dir, IMAGE_COMPONENTS, VARIANTS)
        for method, _ in VARIANTS:
            checkpoint = torch.load(train_dir / f'{method}.pt', map_location='cpu', weights_only=True)
            model = BrainPrior(**checkpoint['config']).eval()
            model.load_state_dict(checkpoint['model'])
            diagnostics[method][seed] = alignment(model, checkpoint, nominal[ids, :2])
            for condition, x in responses.items():
                if method == 'diffusion_05' and condition[1] > 1:
                    continue
                codes = diffusion_predictions(model, checkpoint, x, settings['prior_steps'], settings['generation_seed'])
                record(method, condition, seed, codes)

    with (output / 'per_image.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'noise_multiplier', 'trials', 'training_seed', 'stimulus_id', *METRICS))
        for condition, runs in scores.items():
            for seed, values in runs.items():
                writer.writerows((*condition, seed, image_id, *metric_values)
                                 for image_id, metric_values in zip(ids, values))
    with (output / 'alignment.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'training_seed', 'stimulus_id', 'within_cosine', 'across_cosine'))
        for method, runs in diagnostics.items():
            for seed, (within, across) in runs.items():
                writer.writerows((method, seed, image_id, a, b) for image_id, a, b in zip(ids, within, across))

    summary = summarize(scores, diagnostics, settings['bootstrap_seed'])
    ranking = np.argsort(scores['diffusion_0', 1.0, 1][TRAINING_SEEDS[0]][:, 2], kind='stable')
    columns = np.r_[ranking[:3], ranking[len(ids) // 2 - 1:len(ids) // 2 + 2]]
    summary['failure_grid'] = {'seed': TRAINING_SEEDS[0], 'worst_ids': [ids[i] for i in columns[:3]],
                               'midrank_ids': [ids[i] for i in columns[3:]]}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    rows = {'Target': [target_images[i] for i in columns]}
    for name in ('ridge', *(method for method, _ in VARIANTS)):
        rows[name] = [Image.fromarray(render_shape(representative[name][i])) for i in columns]
    failure_grid(rows, [ids[i] for i in columns], output / 'failures.png')
    write_study_report(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anchor', type=Path, required=True, help='Completed run_simulation output')
    parser.add_argument('--output', type=Path, required=True, help='New directory for the study')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('--output must be a new directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fmri-study-', dir=args.output.parent) as temp:
        result = Path(temp) / 'result'
        result.mkdir()
        run(args.anchor, result)
        result.rename(args.output)


if __name__ == '__main__':
    main()
