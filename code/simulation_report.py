"""Render the simulated experiment's result table and validation curves from run outputs."""
import argparse
import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

LABELS = {
    'baseline': 'Matched baseline',
    'repeat_consistent': 'Repeat consistency',
    'mismatched': 'Mismatched baseline',
}
CURVE_STYLES = {'baseline': ('#235C8D', ()), 'repeat_consistent': ('#B24F27', (5, 3))}
TABLE_METRICS = {
    'psnr_db': ('PSNR (dB)', r'PSNR $\uparrow$', 3),
    'ssim': ('SSIM', r'SSIM $\uparrow$', 4),
    'foreground_iou': ('Foreground IoU', r'IoU $\uparrow$', 4),
    'parameter_mae': ('Parameter MAE', r'MAE $\downarrow$', 4),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validation_plot(train_dir, destination):
    histories = {method: read_json(train_dir / f'{method}.json') for method in CURVE_STYLES}
    losses = [row['validation_noise_mse'] for history in histories.values() for row in history]
    last = max(history[-1]['epoch'] for history in histories.values())
    step = max(0.05, math.ceil((max(losses) - min(losses)) / 0.25) * 0.05)
    bottom = math.floor(min(losses) / step) * step
    top_tick = max(1, math.ceil((max(losses) - bottom) / step))
    top = bottom + top_tick * step
    canvas = Canvas(str(destination), pagesize=(324, 182), invariant=1)
    canvas.setTitle('Validation noise MSE on simulated data')
    left, right, base, ceiling = 46, 311, 29, 166
    ink, grid = HexColor('#263241'), HexColor('#DFE4E9')

    def x(epoch):
        return left + (epoch - 1) / max(last - 1, 1) * (right - left)

    def y(loss):
        return base + (loss - bottom) / (top - bottom) * (ceiling - base)

    canvas.setFont('Times-Roman', 9)
    canvas.setFillColor(ink)
    canvas.setLineWidth(0.5)
    for tick in range(top_tick + 1):
        value = bottom + tick * step
        canvas.setStrokeColor(grid)
        canvas.line(left, y(value), right, y(value))
        canvas.drawRightString(left - 5, y(value) - 3, f'{value:.2f}')
    canvas.setStrokeColor(ink)
    canvas.lines([(left, base, right, base), (left, base, left, ceiling)])
    epochs = sorted({1, last, *(round(last * fraction / 4) for fraction in range(1, 4))} - {0})
    for epoch in epochs:
        canvas.line(x(epoch), base, x(epoch), base - 3)
        canvas.drawCentredString(x(epoch), base - 13, str(epoch))
    canvas.drawCentredString((left + right) / 2, 3, 'Training epoch')
    canvas.saveState()
    canvas.translate(12, (base + ceiling) / 2)
    canvas.rotate(90)
    canvas.drawCentredString(0, 0, 'Validation noise MSE')
    canvas.restoreState()

    for index, (method, history) in enumerate(histories.items()):
        color, dash = CURVE_STYLES[method]
        canvas.setStrokeColor(HexColor(color))
        canvas.setLineWidth(1.4)
        canvas.setDash(dash)
        curve = canvas.beginPath()
        for i, row in enumerate(history):
            point = x(row['epoch']), y(row['validation_noise_mse'])
            (curve.lineTo if i else curve.moveTo)(*point)
        canvas.drawPath(curve)
        legend_x = left + index * 126
        canvas.line(legend_x, 177, legend_x + 18, 177)
        canvas.drawString(legend_x + 23, 174, LABELS[method])
    canvas.save()


def write_results(run_dir):
    directory = run_dir / 'evaluation'
    summary = read_json(directory / 'summary.json')
    metrics = [metric for metric in TABLE_METRICS if metric in summary['means']['baseline']]
    rows = [[LABELS[method], *(f'{scores[key]:.{TABLE_METRICS[key][2]}f}' for key in metrics)]
            for method, scores in summary['means'].items()]
    primary = summary['primary']
    lower, upper = primary['paired_bootstrap_95_ci']
    delta = primary['mean_difference']
    markdown = ['# Simulated reconstruction results', '',
                f'Evaluation used {summary["test_count"]} held-out simulated stimuli.', '',
                '| Condition | ' + ' | '.join(TABLE_METRICS[key][0] for key in metrics) + ' |',
                '|---|' + '---:|' * len(metrics)]
    markdown.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    markdown.extend(['', f'Paired PSNR difference (repeat consistency minus baseline) '
                     f'is {delta:+.3f} dB, with a 95% bootstrap interval '
                     f'[{lower:+.3f}, {upper:+.3f}] dB.'])
    for key, comparison in summary.get('secondary', {}).items():
        lower, upper = comparison['paired_bootstrap_95_ci']
        delta = comparison['mean_difference']
        label = TABLE_METRICS[key][0]
        markdown.append(f'Paired {label} difference is {delta:+.4f} '
                        f'with a 95% bootstrap interval [{lower:+.4f}, {upper:+.4f}].')
    (directory / 'results.md').write_text('\n'.join(markdown) + '\n', encoding='utf-8')
    tex = [r'\begin{tabular}{l' + 'r' * len(metrics) + '}', r'\toprule',
           'Condition & ' + ' & '.join(TABLE_METRICS[key][1] for key in metrics) + r' \\', r'\midrule']
    tex.extend(' & '.join(row) + r' \\' for row in rows)
    tex.extend([r'\bottomrule', r'\end{tabular}'])
    (directory / 'results.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    validation_plot(run_dir / 'train', directory / 'validation.pdf')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    write_results(parser.parse_args().run_dir)
