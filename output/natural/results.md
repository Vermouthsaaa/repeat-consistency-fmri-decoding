# Natural-image simulation

Evaluation used 300 held-out Imagenette photographs and simulated single-trial responses.

| Method | PixCorr | SSIM | CLIP cosine | CLIP 2-way | R@1 | R@5 |
|---|---:|---:|---:|---:|---:|---:|
| Matched ridge | 0.861 | 0.503 | 0.575 | 75.4% | 2.3% | 6.0% |
| Repeat-consistent ridge | 0.860 | 0.503 | 0.575 | 74.9% | 2.0% | 5.7% |
| Mismatched ridge | 0.057 | 0.303 | 0.559 | 61.6% | 0.7% | 3.7% |

## Paired comparison

- PixCorr: -0.0005 (95% interval [-0.0006, -0.0005]).
- SSIM: +0.0000 (95% interval [-0.0001, +0.0001]).
- CLIP cosine: -0.0001 (95% interval [-0.0015, +0.0013]).
- CLIP 2-way: -0.0049 (95% interval [-0.0197, +0.0108]).
- R@1: -0.0033 (95% interval [-0.0100, +0.0000]).
- R@5: -0.0033 (95% interval [-0.0167, +0.0067]).
