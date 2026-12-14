"""Stress-test repeat-derived penalties with fixed photographs and five noise mappings."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

from repeat_covariance import fit_covariance_decoders
from run_natural_simulation import RIDGE_CANDIDATES, photographs, render, response_components, unit_centered

SEEDS = (2026, 2027, 2028, 2029, 2030)
MULTIPLIERS = (0.5, 1.0, 2.0, 4.0)
METHOD_NAMES = {'ridge': 'Ridge', 'isotropic': 'Isotropic', 'matched': 'Matched repeats',
                'shuffled': 'Shuffled repeats', 'oracle': 'Known noise'}


def relative_error(estimate, truth):
    normalized = estimate * (np.trace(truth) / np.trace(estimate))
    return float(np.linalg.norm(normalized - truth) / np.linalg.norm(truth))


def plot(summary, destination):
    names = list(METHOD_NAMES)
    colors = ('#222F3A', '#63819A', '#13735D', '#BD502D', '#8557A4')
    canvas = Canvas(str(destination), pagesize=(388, 194), invariant=1)
    canvas.setTitle('Simulated natural-image noise sensitivity')
    canvas.setFont('Times-Roman', 9)
    left, right, base, top = 41, 376, 35, 151
    values = [r['pixcorr'] for r in summary['conditions']]
    lo, hi = np.floor(min(values) * 10) / 10, np.ceil(max(values) * 10) / 10
    if hi == lo:
        hi += 0.1
    x = lambda level: left + 13 + MULTIPLIERS.index(level) * (right - left - 26) / (len(MULTIPLIERS)-1)
    y = lambda value: base + (value-lo) / (hi-lo) * (top-base)
    for value in np.linspace(lo, hi, round((hi-lo)*10)+1):
        canvas.setStrokeColor(HexColor('#DDE3E8'))
        canvas.setLineWidth(0.5)
        canvas.line(left, y(value), right, y(value))
        canvas.drawRightString(left-5, y(value)-3, f'{value:.1f}')
    canvas.setStrokeColor(HexColor('#222F3A'))
    canvas.lines(((left, base, right, base), (left, base, left, top)))
    for level in MULTIPLIERS:
        canvas.drawCentredString(x(level), 21, f'{level:g}')
    canvas.drawCentredString((left+right)/2, 5, 'Test disturbance multiplier')
    canvas.saveState()
    canvas.translate(12, (base+top)/2)
    canvas.rotate(90)
    canvas.drawCentredString(0, 0, 'PixCorr')
    canvas.restoreState()
    for i, (method, color) in enumerate(zip(names, colors)):
        points = [(x(row['multiplier']), y(row['pixcorr'])) for row in summary['conditions']
                  if row['method'] == method]
        canvas.setStrokeColor(HexColor(color))
        canvas.setFillColor(HexColor(color))
        canvas.setLineWidth(1.3)
        canvas.setDash((4, 2) if method in ('shuffled', 'oracle') else ())
        canvas.lines([(*a, *b) for a, b in zip(points, points[1:])])
        for a,b in points:
            canvas.circle(a,b,1.9,stroke=0,fill=1)
        lx, ly = left + i % 3 * 112, 182 - i // 3 * 14
        canvas.line(lx, ly, lx+14, ly)
        canvas.drawString(lx+19, ly-3, METHOD_NAMES[method])
    canvas.save()


def run(imagenette, output):
    pixels, names = photographs(imagenette, np.random.default_rng(2026), (90, 10, 30))
    targets = unit_centered(pixels[1000:].reshape(300, -1).astype(np.float32))
    outcomes, diagnostics, settings = {}, [], []
    with (output / 'per_image.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('mapping_seed', 'multiplier', 'method', 'photo', 'pixcorr', 'code_mse'))
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            code, signal, nuisance, error, basis = response_components(pixels, rng)
            disturbance = 0.18 * nuisance + 0.10 * error
            nominal = (signal[:, None] + disturbance).astype(np.float32)
            truth = 0.18**2 * (basis.astype(np.float64).T @ basis) + np.eye(signal.shape[1]) * 0.10**2
            mean, scale, bias, weights, alpha, penalties = fit_covariance_decoders(
                nominal[:900], code[:900], nominal[900:1000, 0], code[900:1000],
                RIDGE_CANDIDATES, rng, noise_covariance=truth, clip=(0, 1))
            actual = penalties['oracle']
            for name in ('isotropic', 'matched', 'shuffled'):
                diagnostics.append({'mapping_seed': seed, 'method': name,
                                    'relative_covariance_error': relative_error(penalties[name], actual)})
            settings.append({'mapping_seed': seed, 'ridge_alpha': alpha})
            for multiplier in MULTIPLIERS:
                trial = (signal[1000:] + multiplier * disturbance[1000:, 0] - mean) / scale
                for method, weight in weights.items():
                    predicted = np.clip(trial @ weight + bias, 0, 1)
                    mse = np.square(predicted - code[1000:]).mean(1)
                    reconstructed = np.stack([np.asarray(render(row)).reshape(-1) for row in predicted])
                    correlations = (unit_centered(reconstructed.astype(np.float32)) * targets).sum(1)
                    writer.writerows((seed, multiplier, method, stimulus, score, loss)
                                     for stimulus, score, loss in zip(names[1000:], correlations, mse))
                    outcomes.setdefault((method, multiplier), []).append((float(correlations.mean()), float(mse.mean())))
            print(f'Completed mapping {seed}.', flush=True)
    conditions = [{'method': name, 'multiplier': level, 'pixcorr': float(np.mean(rows, axis=0)[0]),
                   'code_mse': float(np.mean(rows, axis=0)[1]),
                   'pixcorr_by_seed': [row[0] for row in rows]}
                  for (name, level), rows in outcomes.items()]
    summary = {'mapping_seeds': SEEDS, 'test_count_per_mapping': 300, 'multipliers': MULTIPLIERS,
               'conditions': conditions, 'shape_diagnostics': diagnostics, 'settings': settings,
               'penalty_strength': 0.1, 'penalty_trace': 768}
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    plot(summary, output/'noise.pdf')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imagenette', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    run(args.imagenette, args.output)
