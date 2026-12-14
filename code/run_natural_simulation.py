"""Reconstruct held-out Imagenette crops from simulated voxel responses on CPU."""
import argparse
import csv
import json
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageFont, ImageOps

from evaluate import paired_interval, pixel_ssim, save_grid

PHOTO_SIZE = 128
LOW_SIZE = 20
VOXELS = 768
REPEATS = 3
CONSISTENCY_WEIGHT = 0.1
RIDGE_CANDIDATES = (0.0001, 0.001, 0.01, 0.1)
CHANNEL_MEAN = np.array([0.48145466, 0.45782750, 0.40821073], dtype=np.float32)
CHANNEL_SD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
LABELS = {'baseline': 'Matched ridge', 'repeat_consistent': 'Repeat-consistent ridge',
          'mismatched': 'Mismatched ridge'}
METRICS = {'pixcorr': 'PixCorr', 'ssim': 'SSIM', 'clip_cosine': 'CLIP cosine',
           'clip_2way': 'CLIP 2-way', 'recall1': 'R@1', 'recall5': 'R@5'}


def photographs(archive, rng, counts):
    groups = {}
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            parts = PurePosixPath(member.name).parts
            if len(parts) == 4 and parts[1] in ('train', 'val') and member.isfile():
                if PurePosixPath(member.name).suffix.lower() in ('.jpeg', '.jpg', '.png'):
                    groups.setdefault((parts[1], parts[2]), []).append(member.name)
    categories = sorted(category for split, category in groups if split == 'train')
    if len(categories) != 10:
        raise ValueError('Expected the ten official Imagenette classes')
    train, validation, test = [], [], []
    for cat in categories:
        pool = sorted(groups['train', cat])
        selection = rng.choice(pool, size=counts[0] + counts[1], replace=False).tolist()
        train.extend(selection[:counts[0]])
        validation.extend(selection[counts[0]:])
        test.extend(rng.choice(sorted(groups['val', cat]), size=counts[2], replace=False).tolist())
    filenames = [*train, *validation, *test]
    positions = {name: index for index, name in enumerate(filenames)}
    pixels = np.empty((len(filenames), PHOTO_SIZE, PHOTO_SIZE, 3), dtype=np.uint8)
    found = set()
    with tarfile.open(archive, 'r|gz') as source:
        for member in source:
            if member.name not in positions:
                continue
            stream = source.extractfile(member)
            with Image.open(stream) as image:
                cropped = ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'),
                                       (PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.BICUBIC)
                pixels[positions[member.name]] = np.asarray(cropped)
            found.add(member.name)
    if found != positions.keys():
        raise ValueError('The archive changed during image selection')
    return pixels, filenames


def response_components(pixels, rng):
    low = np.stack([np.asarray(Image.fromarray(image).resize((LOW_SIZE, LOW_SIZE),
                                                             Image.Resampling.BOX)) for image in pixels])
    code = low.reshape(len(low), -1).astype(np.float32) / 255
    dimensions = code.shape[1]
    projection = rng.standard_normal((dimensions, VOXELS), dtype=np.float32) / np.sqrt(dimensions)
    nuisance_projection = rng.standard_normal((32, VOXELS), dtype=np.float32) / np.sqrt(32)
    signal = (2 * code - 1) @ projection
    nuisance = rng.standard_normal((len(code), REPEATS, 32), dtype=np.float32) @ nuisance_projection
    error = rng.standard_normal((len(code), REPEATS, VOXELS), dtype=np.float32)
    return code, signal, nuisance, error, nuisance_projection


def simulate(pixels, rng):
    code, signal, nuisance, error, _ = response_components(pixels, rng)
    return code, (signal[:, None] + 0.18 * nuisance + 0.10 * error).astype(np.float32)


def fit_decoders(train, targets, validation, validation_targets):
    mean = train.mean(axis=(0, 1), dtype=np.float64)
    scale = train.std(axis=(0, 1), dtype=np.float64).clip(min=1e-6)
    x = (train - mean) / scale
    y_mean = targets.mean(axis=0, dtype=np.float64)
    y = targets - y_mean
    design = x.reshape(-1, VOXELS)
    normal = (design.T @ design) / len(design)
    rhs = design.T @ np.repeat(y, REPEATS, axis=0) / len(design)
    paired = np.concatenate([x[:, a] - x[:, b] for a, b in ((0, 1), (0, 2), (1, 2))])
    repeat_normal = paired.T @ paired / len(paired)
    eye = np.eye(VOXELS)
    trial = (validation[:, 0] - mean) / scale
    baseline_fits = {alpha: np.linalg.solve(normal + alpha * eye, rhs) for alpha in RIDGE_CANDIDATES}
    alpha = min(baseline_fits, key=lambda a: np.square(np.clip(trial @ baseline_fits[a] + y_mean, 0, 1)
                                                      - validation_targets).mean())
    consistent = np.linalg.solve(normal + alpha * eye + CONSISTENCY_WEIGHT * repeat_normal, rhs)
    return mean, scale, y_mean, baseline_fits[alpha], consistent, alpha


def render(code):
    low = np.rint(np.clip(code, 0, 1).reshape(LOW_SIZE, LOW_SIZE, 3) * 255).astype(np.uint8)
    return Image.fromarray(low).resize((PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.BICUBIC)


def clip_embedding(session, images):
    result = []
    for start in range(0, len(images), 16):
        batch = [np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32) / 255
                 for image in images[start:start + 16]]
        rgb = (np.stack(batch) - CHANNEL_MEAN) / CHANNEL_SD
        pixels = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))
        embedding = session.run(['image_embeds'], {'pixel_values': pixels})[0]
        if not np.isfinite(embedding).all():
            raise ValueError('The CLIP encoder returned a nonfinite embedding')
        result.append(embedding)
    return np.concatenate(result)


def unit_rows(values):
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError('Undefined correlation or cosine for a constant vector')
    return values / norm


def unit_centered(values):
    return unit_rows(values - values.mean(axis=1, keepdims=True))


def feature_scores(prediction, target):
    prediction, target = prediction.astype(np.float64), target.astype(np.float64)
    cosine = unit_rows(prediction) @ unit_rows(target).T
    pearson = unit_centered(prediction) @ unit_centered(target).T
    n = len(cosine)
    different = ~np.eye(n, dtype=bool)
    target_scores = np.diag(pearson)[None, :]
    two_way = (((target_scores > pearson) + 0.5 * (target_scores == pearson)) * different).sum(0) / (n - 1)
    ranks = 1 + ((cosine >= np.diag(cosine)[:, None]) & different).sum(1)
    return np.diag(cosine), two_way, ranks


def write_table(output, summary):
    columns = list(METRICS.values())
    labels = ['PixCorr', 'SSIM', 'CLIP cos.', 'CLIP 2-way', 'R@1', 'R@5']
    rows = []
    for method, scores in summary['means'].items():
        cells = [f'{scores[name]:.3f}' if index < 3 else f'{scores[name]:.1%}'
                 for index, name in enumerate(METRICS)]
        rows.append([LABELS[method], *cells])
    tex = [r'\begin{tabular}{lrrrrrr}', r'\toprule', 'Condition & ' + ' & '.join(labels) + r' \\', r'\midrule']
    tex.extend(' & '.join(row).replace('%', r'\%') + r' \\' for row in rows)
    tex += [r'\bottomrule', r'\end{tabular}']
    (output / 'results.tex').write_text('\n'.join(tex) + '\n')
    md = ['# Natural-image simulation', '', f'Evaluation used {summary["test_count"]} held-out '
          'Imagenette photographs and simulated single-trial responses.', '',
          '| Method | ' + ' | '.join(columns) + ' |', '|---|' + '---:|' * len(columns)]
    md.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    md += ['', '## Paired comparison', '']
    for key, stats in summary['paired'].items():
        low, high = stats['bootstrap_95_ci']
        md.append(f'- {METRICS[key]}: {stats["mean_difference"]:+.4f} (95% interval [{low:+.4f}, {high:+.4f}]).')
    (output / 'results.md').write_text('\n'.join(md) + '\n')


def run(archive, clip_model, output, seed, quick):
    torch.set_num_threads(1)
    ort.disable_telemetry_events()
    counts = (8, 2, 2) if quick else (90, 10, 30)
    rng = np.random.default_rng(seed)
    pixels, filenames = photographs(archive, rng, counts)
    low, responses = simulate(pixels, rng)
    train_n, val_n, test_n = np.array(counts) * 10
    test_start = train_n + val_n
    mean, scale, target_mean, baseline, consistent, alpha = fit_decoders(
        responses[:train_n], low[:train_n], responses[train_n:test_start], low[train_n:test_start])
    targets = [Image.fromarray(img) for img in pixels[test_start:]]
    x = (responses[test_start:, 0] - mean) / scale
    mismatched = np.roll(np.arange(test_n), -1)
    predictions = {'baseline': x @ baseline + target_mean,
                   'repeat_consistent': x @ consistent + target_mean,
                   'mismatched': x[mismatched] @ baseline + target_mean}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(clip_model), sess_options=options, providers=['CPUExecutionProvider'])
    target_features = clip_embedding(session, targets)
    target_rgb = unit_centered(pixels[test_start:].reshape(test_n, -1).astype(np.float32))
    print(f'Encoded {test_n} held-out target photos.', flush=True)
    folders = {method: output / method for method in LABELS}
    results = {}
    features = {'target': target_features}
    with (output / 'per_image.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('test_id', 'source_id', 'method', *METRICS, 'retrieval_rank'))
        for method, codes in predictions.items():
            images = [render(code) for code in codes]
            image_dir = folders[method] / 'images'
            image_dir.mkdir(parents=True)
            for index, image in enumerate(images):
                image.save(image_dir / f'{index}.png')
            flat = np.stack([np.asarray(image).reshape(-1) for image in images]).astype(np.float32)
            pixcorr = (unit_centered(flat) * target_rgb).sum(1)
            ssim = [pixel_ssim(target, image) for target, image in zip(targets, images)]
            features[method] = clip_embedding(session, images)
            clip_cos, clip_two, rank = feature_scores(features[method], target_features)
            scores = np.column_stack((pixcorr, ssim, clip_cos, clip_two, rank <= 1, rank <= 5))
            results[method] = scores
            sources = mismatched if method == 'mismatched' else range(test_n)
            writer.writerows((i, source, method, *score, r)
                             for i, (source, score, r) in enumerate(zip(sources, scores, rank)))
            print(f'Evaluated {method}: {test_n} photos.', flush=True)
    differences = results['repeat_consistent'] - results['baseline']
    summary = {'source': 'Imagenette v2 (160 px)', 'response_source': 'simulated', 'test_count': int(test_n),
               'train_count': int(train_n), 'validation_count': int(val_n), 'seed': seed,
               'ridge_alpha': alpha, 'consistency_weight': CONSISTENCY_WEIGHT,
               'clip_model': 'OpenAI CLIP ViT-B/32, Xenova uint8 vision ONNX',
               'onnxruntime_version': ort.__version__,
               'means': {name: dict(zip(METRICS, values.mean(0).tolist())) for name, values in results.items()},
               'paired': {key: {'mean_difference': float(diff.mean()),
                                'bootstrap_95_ci': paired_interval(diff, seed + 1)}
                          for key, diff in zip(METRICS, differences.T)}}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (output / 'stimuli.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('archive_member', 'split', 'index_within_split'))
        for split, start, end in (('train', 0, train_n), ('validation', train_n, test_start),
                                  ('test', test_start, len(filenames))):
            writer.writerows((name, split, index) for index, name in enumerate(filenames[start:end]))
    np.savez_compressed(output / 'clip_embeddings.npz', **features)
    example_ids = [counts[2] * group for group in range(6)]
    save_grid(SimpleNamespace(image=targets.__getitem__), folders, example_ids,
              output / 'reconstructions.png', id_prefix='ID', label_font=ImageFont.load_default(size=16))
    write_table(output, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imagenette', type=Path, required=True)
    parser.add_argument('--clip-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', default=2026, type=int)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    if args.output.exists() or args.seed < 0:
        parser.error('Use a new output directory and a nonnegative seed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fmri-photos-', dir=args.output.parent) as temporary:
        result = Path(temporary) / 'result'
        result.mkdir()
        run(args.imagenette, args.clip_model, result, args.seed, args.quick)
        result.rename(args.output)


if __name__ == '__main__':
    main()
