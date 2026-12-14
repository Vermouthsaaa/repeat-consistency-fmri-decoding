"""Draw study tables and figures from measured outputs."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

LABELS = {'ridge': 'Ridge', 'diffusion_0': 'Diffusion 0',
          'diffusion_01': 'Diffusion 0.1', 'diffusion_05': 'Diffusion 0.5'}
STYLES = {'ridge': ('#333333', ()), 'diffusion_0': ('#18608A', ()),
          'diffusion_01': ('#B94A28', (4, 2)), 'diffusion_05': ('#786391', (1, 2))}


def failure_grid(rows, ids, path):
    size, labels, heading, gap = 112, 133, 55, 3
    font = ImageFont.load_default(size=16)
    pitch = size + gap
    canvas = Image.new('RGB', (labels + pitch * len(ids), heading + pitch * len(rows)), 'white')
    draw = ImageDraw.Draw(canvas)
    for start, label in ((0, 'Lowest baseline IoU'), (3, 'Mid-ranked baseline IoU')):
        draw.text((labels + (start + 1.5) * pitch, 2), label, fill='#172635', font=font, anchor='mt')
    for col, image_id in enumerate(ids):
        draw.text((labels + col * pitch + size / 2, 28), f'Sim. {image_id}',
                  fill='#172635', font=font, anchor='mt')
    for row, (name, images) in enumerate(rows.items()):
        y = heading + row * pitch
        draw.text((5, y + size / 2), LABELS.get(name, name), fill='#172635', font=font, anchor='lm')
        for col, image in enumerate(images):
            canvas.paste(image.resize((size, size), Image.Resampling.BICUBIC), (labels + col * pitch, y))
    canvas.save(path)


def robustness_plot(path, data):
    canvas = Canvas(str(path), pagesize=(510, 177), invariant=1)
    canvas.setTitle('Held-out response-noise sensitivity in simulation')
    ink, grid = HexColor('#263241'), HexColor('#DBE2EA')
    canvas.setFont('Times-Roman', 10)
    canvas.setFillColor(ink)
    for index, (name, (color, dash)) in enumerate(STYLES.items()):
        x = 49 + index * 114
        canvas.setStrokeColor(HexColor(color))
        canvas.setDash(dash)
        canvas.setLineWidth(1.6)
        canvas.line(x, 165, x + 21, 165)
        canvas.drawString(x + 26, 162, LABELS[name])
    for index, (metric, label, step) in enumerate((('psnr_db', 'PSNR (dB)', 2.0),
                                                    ('foreground_iou', 'Foreground IoU', 0.2))):
        left, right = 47 + index * 252, 239 + index * 252
        base, ceiling = 33, 150
        values = [row['means'][metric] for row in data]
        minimum = math.floor(min(values) / step) * step
        ticks = math.ceil((max(values) - minimum) / step)
        maximum = minimum + step * ticks
        if maximum == minimum:
            maximum += step
            ticks += 1

        def x(noise):
            return left + 13 + (right - left - 26) * (noise - 0.5) / 1.5

        def y(value):
            return base + (value - minimum) / (maximum - minimum) * (ceiling - base)

        canvas.setDash(())
        canvas.setLineWidth(0.5)
        canvas.setStrokeColor(grid)
        for tick in range(ticks + 1):
            value = minimum + tick * step
            canvas.line(left, y(value), right, y(value))
            canvas.drawRightString(left - 5, y(value) - 3, f'{value:g}')
        canvas.setStrokeColor(ink)
        canvas.lines(((left, base, right, base), (left, base, left, ceiling)))
        for noise in sorted({row['noise'] for row in data}):
            canvas.line(x(noise), base, x(noise), base - 3)
            canvas.drawCentredString(x(noise), base - 13, f'{noise:g}')
        canvas.drawCentredString((left + right) / 2, 5, 'Test noise multiplier')
        canvas.saveState()
        canvas.translate(left - 34, (base + ceiling) / 2)
        canvas.rotate(90)
        canvas.drawCentredString(0, 0, label)
        canvas.restoreState()
        for name, (color, dash) in STYLES.items():
            rows = sorted((row for row in data if row['method'] == name), key=lambda row: row['noise'])
            points = [(x(row['noise']), y(row['means'][metric])) for row in rows]
            canvas.setStrokeColor(HexColor(color))
            canvas.setFillColor(HexColor(color))
            canvas.setDash(dash)
            canvas.setLineWidth(1.6)
            canvas.lines([(*a, *b) for a, b in zip(points, points[1:])])
            for point in points:
                canvas.circle(*point, 2, stroke=0, fill=1)
        canvas.setFillColor(ink)
    canvas.save()


def table(path, title, rows):
    lines = [r'\begin{tabular}{l' + 'r' * (len(title) - 1) + '}', r'\toprule',
             ' & '.join(title) + r' \\', r'\midrule']
    lines += [' & '.join(row) + r' \\' for row in rows]
    lines += [r'\bottomrule', r'\end{tabular}']
    path.write_text('\n'.join(lines) + '\n')


def write_study_report(directory):
    summary = json.loads((directory / 'summary.json').read_text())
    conditions = summary['conditions']
    single = [row for row in conditions if row['trials'] == 1]
    nominal = [row for row in single if row['noise'] == 1]
    metrics = ('psnr_db', 'ssim', 'foreground_iou', 'parameter_mae')
    table(directory / 'nominal.tex', ('Method', r'PSNR $\uparrow$', r'SSIM $\uparrow$',
                                      r'IoU $\uparrow$', r'MAE $\downarrow$'),
          [[LABELS[row['method']], f'{row["means"]["psnr_db"]:.3f}',
            *(f'{row["means"][key]:.4f}' for key in metrics[1:])] for row in nominal])
    robustness_plot(directory / 'noise_sweep.pdf', single)

    def nominal_score(method, trials):
        return next(row['means']['psnr_db'] for row in conditions
                    if row['method'] == method and row['noise'] == 1 and row['trials'] == trials)

    rows = []
    for method in ('ridge', 'diffusion_0', 'diffusion_01'):
        one, three = nominal_score(method, 1), nominal_score(method, 3)
        rows.append([LABELS[method], f'{one:.3f}', f'{three:.3f}', f'{three-one:+.3f}'])
    table(directory / 'trial_average.tex', ('Method', 'One', 'Three', r'$\Delta$ dB'), rows)
    table(directory / 'alignment.tex', ('Method', 'Within', 'Across', 'Gap'),
          [[LABELS[name], *(f'{values[k]:.3f}' for k in ('within', 'across', 'gap'))]
           for name, values in summary['alignment'].items()])

    lines = ['# Extended simulated reconstruction study', '',
             'All scores are measured on simulated responses. PSNR is in dB.', '',
             '| Method | Test noise | Trials | PSNR | Seed SD (PSNR) | SSIM | Foreground IoU | Parameter MAE |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in conditions:
        seed_sd = row['training_seed_sd_psnr']
        values = [f'{row["means"][key]:.4f}' for key in metrics]
        sd = f'{seed_sd:.4f}' if seed_sd is not None else '—'
        lines.append('| ' + ' | '.join([LABELS[row['method']], str(row['noise']), str(row['trials']),
                                        values[0], sd, *values[1:]]) + ' |')
    lines += ['', '## Paired PSNR contrasts', '']
    for contrast in summary['contrasts']:
        values = contrast['metrics']['psnr_db']
        low, high = values['ci95']
        lines.append(f'- {contrast["contrast"]} = {values["mean"]:+.3f} dB '
                     f'(95% stimulus interval [{low:+.3f}, {high:+.3f}]).')
    (directory / 'results.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_dir', type=Path)
    write_study_report(parser.parse_args().study_dir)
