"""Evaluate repeat regularization on the Shen et al. visual fMRI benchmark."""
import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.io import loadmat

from repeat_covariance import fit_covariance_decoders

SUBJECTS = ('sub-01', 'sub-02', 'sub-03')
ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
METRICS = ('feature_cosine', 'recall1', 'recall5')
METHODS = {'ridge': 'Ridge', 'isotropic': 'Isotropic', 'matched': 'Matched repeats',
           'shuffled': 'Shuffled repeats'}


def load_features(path):
    with ZipFile(path) as archive:
        return {PurePosixPath(name).stem: loadmat(io.BytesIO(archive.read(name)))['feat'][0].mean((1, 2))
                for name in archive.namelist() if name.endswith('.mat')}


def image_name(encoded):
    synset, exemplar = divmod(round(float(encoded) * 1_000_000), 1_000_000)
    return f'n{synset:08d}_{exemplar}'


def load_fmri(path, repeats):
    with h5py.File(path, 'r') as file:
        data = file['dataset']
        names = [key.decode() for key in file['metadata/key'][:]]
        meta = file['metadata/value'][:]
        index = {name: i for i, name in enumerate(names)}
        columns = {name: int(np.flatnonzero(meta[index[name]] == 1).item())
                   for name in ('stimulus_id', 'Run', 'Block')}
        keys = np.array([image_name(s) for s in data[:, columns['stimulus_id']]])
        runs = data[:, columns['Run']].astype(int)
        blocks = data[:, columns['Block']].astype(int)
        if len(set(zip(runs, blocks))) != len(keys):
            raise ValueError(f'{path.name}: repeated run and block key')
        voxels = np.flatnonzero(meta[index['ROI_VC']] == 1)
        coords = meta[[index[name] for name in ('voxel_x', 'voxel_y', 'voxel_z')]][:, voxels]
        images = np.unique(keys)
        rows = [np.flatnonzero(keys == stimulus) for stimulus in images]
        if any(len(r) != repeats or len(set(runs[r])) != repeats for r in rows):
            raise ValueError(f'{path.name}: unexpected repeat count or repeated run')
        order = np.stack([r[np.lexsort((blocks[r], runs[r]))] for r in rows])
        values = data.astype('float32')[:, :int(voxels[-1]) + 1]
    return images, values, voxels, coords, order, runs, blocks


def reliable_voxels(values, candidate_indices, training_rows, limit):
    scores = []
    for start in range(0, len(candidate_indices), 512):
        indices = candidate_indices[start:start + 512]
        x = values[training_rows[..., None], indices].astype(np.float64)
        noise = x.var(axis=1, ddof=1).mean(axis=0)
        between = x.mean(axis=1).var(axis=0, ddof=1)
        scores.extend((between - noise / x.shape[1]) / np.maximum(noise, 1e-8))
    return np.argsort(-np.asarray(scores), kind='stable')[:limit]


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def subject_scores(root, name, train_features, test_features, writer, args):
    t_images, t_values, t_roi, t_coords, t_rows, _, _ = load_fmri(root / f'{name}-train.h5', 5)
    q_images, q_values, q_roi, q_coords, q_rows, q_runs, q_blocks = load_fmri(root / f'{name}-test.h5', 24)
    if set(t_images) != train_features.keys() or set(q_images) != test_features.keys() or np.intersect1d(t_images, q_images).size:
        raise ValueError(f'{name}: the official features and brain-response IDs do not align')
    if not np.array_equal(t_coords, q_coords):
        raise ValueError(f'{name}: train/test voxel coordinates differ')
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(t_images))
    training, val = order[200:], order[:200]
    subset = reliable_voxels(t_values, t_roi, t_rows[training], args.voxels)
    training_x = t_values[t_rows[training][..., None], t_roi[subset]]
    validation_x = t_values[t_rows[val, 0, None], t_roi[subset]]
    q_x = q_values[q_rows[..., None], q_roi[subset]]
    t_features = np.stack([train_features[label] for label in t_images])
    q_features = np.stack([test_features[label] for label in q_images])
    del t_values, q_values
    mean, scale, bias, models, alpha, _ = fit_covariance_decoders(training_x, t_features[training],
        validation_x, t_features[val], ALPHAS, rng, strength=0.1)
    target = unit(q_features.astype(np.float64) - bias)
    test = (q_x - mean) / scale
    indices = np.arange(len(q_images))
    outcomes = {}
    for method, weights in models.items():
        predicted = unit(test @ weights)
        similarities = predicted @ target.T
        diagonal = similarities[indices, :, indices]
        nonmatches = ~np.eye(len(q_images), dtype=bool)[:, None, :]
        ranks = 1 + ((similarities >= diagonal[..., None]) & nonmatches).sum(-1)
        scores = np.stack((diagonal, ranks <= 1, ranks <= 5), axis=-1)
        outcomes[method] = scores.mean(axis=1)
        for i, image in enumerate(q_images):
            writer.writerows((name, method, image, int(q_runs[row]), int(q_blocks[row]), *values, int(rank))
                             for row, values, rank in zip(q_rows[i], scores[i], ranks[i]))
    return q_images, outcomes, {'subject': name, 'selected_voxels': len(subset), 'alpha': alpha,
                               'training_images': len(training), 'validation_images': len(val),
                               'test_images': len(q_images), 'blocks_per_test_image': q_rows.shape[1],
                               'validation_ids': t_images[val].tolist()}


def run(directory, output, args):
    train_features = load_features(directory / 'train_pool5.zip')
    test_features = load_features(directory / 'test_pool5.zip')
    per_subject, fitted = {}, []
    reference = np.array(sorted(test_features))
    with (output/'per_block.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('subject', 'method', 'stimulus', 'run', 'block', *METRICS, 'rank'))
        for subject in SUBJECTS:
            images, outcomes, settings = subject_scores(directory, subject, train_features, test_features, writer, args)
            np.testing.assert_array_equal(images, reference)
            per_subject[subject] = outcomes
            fitted.append(settings)
            print(f'Evaluated {subject} on {len(images)} held-out stimuli.', flush=True)
    average = {method: np.stack([outcomes[method] for outcomes in per_subject.values()]).mean(0)
               for method in METHODS}
    draws = np.random.default_rng(args.seed+1).integers(len(reference), size=(2000, len(reference)))
    comparisons = {}
    for method in ('isotropic', 'matched', 'shuffled'):
        diff = average[method] - average['ridge']
        lower, upper = np.quantile(diff[draws].mean(1), [0.025, 0.975], axis=0)
        comparisons[method] = {key: {'mean': float(delta), 'interval': [float(a), float(b)]}
                               for key, delta, a, b in zip(METRICS, diff.mean(0), lower, upper)}
    summary = {'dataset': 'Shen et al. (2019), original visual-cortex natural-image block data',
               'seed': args.seed, 'gallery_size': len(reference), 'fitted': fitted,
               'ridge_grid': ALPHAS, 'penalty_strength': 0.1,
               'subjects': {subject: {method: dict(zip(METRICS, values.mean(0).tolist()))
                                       for method, values in outcomes.items()}
                            for subject, outcomes in per_subject.items()},
               'means': {method: dict(zip(METRICS, values.mean(0).tolist())) for method, values in average.items()},
               'paired_vs_ridge': comparisons}
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = [r'\begin{tabular}{lrrr}', r'\toprule', r'Condition & Cosine & R@1 & R@5 \\', r'\midrule']
    for method, scores in summary['means'].items():
        cosine, first, fifth = (scores[m] for m in METRICS)
        lines.append(f'{METHODS[method]} & {cosine:.3f} & {first*100:.2f}\\% & {fifth*100:.2f}\\% ' + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (output/'results.tex').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--voxels', type=int, default=512)
    args = parser.parse_args()
    if args.seed < 0 or args.voxels < 1:
        parser.error('Use a nonnegative seed and at least one voxel')
    args.output.mkdir(parents=True)
    run(args.data, args.output, args)
