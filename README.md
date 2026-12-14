# What Does Repeat Consistency Preserve? A Study of Single-Presentation Visual Decoding

**Junwei Liu (刘俊玮)** · Beijing University of Posts and Telecommunications · [2026111218@bupt.cn](mailto:2026111218@bupt.cn)

[Paper PDF](https://github.com/Vermouthsaaa/repeat-consistency-fmri-decoding/blob/main/paper.pdf) · [LaTeX source](paper/main.tex) · [Experiment outputs](output)

## Overview

Repeated presentations of an image provide multiple fMRI responses during training. At inference, a visual decoder may have only one response. This study asks whether explicitly bringing representations of the same stimulus closer together helps preserve enough information to reconstruct or identify it from a single response.

We study two forms of consistency. A linear decoder penalizes differences between predictions made from repeated responses. This penalty weights the decoder by the second moment of the response differences. A conditional diffusion prior instead penalizes the cosine distance between conditions encoded from repeated responses. We evaluate both approaches with stimulus-level holdouts and compare them against matched training baselines and controls.

### Results at a glance

| Experiment | Held-out evaluation | Main observation |
| --- | --- | --- |
| Natural photographs, simulated responses | Reconstruction and CLIP-based retrieval for 300 Imagenette images | Ridge achieved 0.861 pixel correlation and 75.4% two-way identification. Top-1 retrieval in a 300-image gallery was 2.3%. Repeat consistency showed no clear retrieval gain. |
| Covariance controls, simulated responses | Five simulated mappings on a fixed 300-image test split | Matched repeats estimated nuisance covariance more accurately than shuffled repeats. At 4× test disturbance, pixel correlation was 0.739 with matched repeats and 0.767 with isotropic regularization. |
| Shape diffusion, simulated responses | Reconstruction on 160 held-out shapes, with a three-seed weight ablation | At a consistency weight of 0.1, the mean within-stimulus cosine increased from 0.973 to 0.989 and the within-minus-across gap fell from 0.253 to 0.208. At nominal noise, PSNR fell by 0.347 dB (95% stimulus-bootstrap interval [−0.578, −0.098]). |
| Recorded visual fMRI | Single-block feature retrieval for 50 images in three participants | Top-1 retrieval was 11.75% with matched repeats and 11.81% with ridge. The paired change was −0.06 percentage points (95% stimulus-bootstrap interval [−0.28, +0.17]). |

![Held-out Imagenette photographs and reconstructions from simulated voxel responses](output/natural/reconstructions.png)

*Each column shows one held-out target. The middle rows use a matched simulated response. The final row uses another stimulus's simulated response.*

The reconstruction experiments use simulated voxel responses. The recorded-fMRI experiment evaluates image-feature retrieval from individual released presentation blocks. Its intervals quantify stimulus variability for the fixed gallery and participants. The NSD image-reconstruction protocol is provided as an extension and has no reported reconstruction scores.

## Installation

Use Python 3.10–3.12. The four reported experiments run on CPU. The shape experiment generates its own inputs and can be run without pretrained weights or external datasets after installing the dependencies.

```bash
git clone https://github.com/Vermouthsaaa/repeat-consistency-fmri-decoding.git
cd repeat-consistency-fmri-decoding
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run the commands from the repository root. Each `--output` must point to a new directory. The commands below write to `runs/`. The archived results in `output/` provide the manuscript tables and figures. See the archived [simulation settings](output/simulation/settings.json) and [study settings](output/study/settings.json) for model configuration, seeds, and software versions.

## Reproduce the experiments

### 1. Controlled shape reconstruction

The simulator generates three responses per shape and uses 960 training, 160 validation, and 160 test stimuli. The primary comparison matches training data, initialization, and sampling across diffusion arms. The study then sweeps the consistency weight and test noise, compares ridge with diffusion, and tests the effect of averaging three responses at inference.

```bash
# Optional smoke test
python code/run_simulation.py --quick --output runs/shape-smoke

# Full experiment and ablations
python code/run_simulation.py --seed 2026 --output runs/shape
python code/run_study.py --anchor runs/shape --output runs/shape-study
```

Compare `runs/shape/evaluation/summary.json` with the [archived primary comparison](output/simulation/evaluation/summary.json). The ablations write `summary.json`, `per_image.csv`, `alignment.csv`, and a failure-case grid. The [archived study summary](output/study/summary.json) records the changes across weights, training seeds, and noise levels. Use the full shape run as the study anchor.

### 2. Natural-photo reconstruction

Download the 160-pixel Imagenette v2 archive and the quantized CLIP ViT-B/32 vision encoder. The experiment uses 900 training, 100 validation, and 300 held-out test images, balanced across ten classes. A ridge decoder reconstructs a low-resolution RGB grid from one simulated response. The CLIP encoder scores the resulting images.

```bash
mkdir -p data/natural
curl -fL https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz \
  -o data/natural/imagenette2-160.tgz
curl -fL https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_uint8.onnx \
  -o data/natural/vision_model_uint8.onnx

python code/run_natural_simulation.py \
  --imagenette data/natural/imagenette2-160.tgz \
  --clip-model data/natural/vision_model_uint8.onnx \
  --seed 2026 --output runs/natural
```

| Input | SHA-256 used for the archived run |
| --- | --- |
| `imagenette2-160.tgz` | `64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5` |
| `vision_model_uint8.onnx` | `b95448754a6ae56964ec80c570c80bb9863787ee85f51b664abed8c0e5f22a7a` |

The script writes PixCorr, SSIM, CLIP cosine, two-way identification, and gallery retrieval scores to `per_image.csv` and `summary.json`. The [stimulus manifest](output/natural/stimuli.csv) records the selected images and their split. The optional `--quick` flag uses a smaller split and a 20-image gallery.

### 3. Covariance controls

This experiment uses the same Imagenette archive. It compares ridge with trace-matched isotropic, matched-repeat, shuffled-repeat, and known-covariance penalties across five simulated mappings.

```bash
python code/run_covariance_simulation.py \
  --imagenette data/natural/imagenette2-160.tgz --output runs/covariance
```

The run produces [per-image scores](output/covariance/per_image.csv), a [summary](output/covariance/summary.json) with relative covariance errors by mapping, and the [noise sweep](output/covariance/noise.pdf).

### 4. Feature retrieval from recorded fMRI

Use the preprocessed visual-cortex responses and VGG19 pool5 features released by Shen et al. Each participant contributes 1,000 training and 200 validation image identities. A held-out 50-image gallery is shared across subjects. Each query uses one presentation block. Scores are aggregated across 24 queries per test image and participant.

Download the following files from the [Figshare dataset, version 16](https://figshare.com/articles/dataset/Deep_Image_Reconstruction/7033577/16). Save them under `data/recorded/` using the exact local filenames below and keep the feature archives as ZIP files.

| Local filename | File in the data release |
| --- | --- |
| `sub-01-train.h5` | [sub-01_perceptionNaturalImageTraining_original_VC.h5](https://figshare.com/ndownloader/files/14830643) |
| `sub-01-test.h5` | [sub-01_perceptionNaturalImageTest_original_VC.h5](https://figshare.com/ndownloader/files/14830631) |
| `sub-02-train.h5` | [sub-02_perceptionNaturalImageTraining_original_VC.h5](https://figshare.com/ndownloader/files/14830712) |
| `sub-02-test.h5` | [sub-02_perceptionNaturalImageTest_original_VC.h5](https://figshare.com/ndownloader/files/14830697) |
| `sub-03-train.h5` | [sub-03_perceptionNaturalImageTraining_original_VC.h5](https://figshare.com/ndownloader/files/14830862) |
| `sub-03-test.h5` | [sub-03_perceptionNaturalImageTest_original_VC.h5](https://figshare.com/ndownloader/files/14830856) |
| `train_pool5.zip` | [features-ImageNetTraining-caffe-VGG19-pool5.zip](https://figshare.com/ndownloader/files/24603722) |
| `test_pool5.zip` | [features-ImageNetTest-caffe-VGG19-pool5.zip](https://figshare.com/ndownloader/files/24606695) |

```bash
python code/evaluate_recorded_fmri.py \
  --data data/recorded --seed 2026 --voxels 512 --output runs/recorded
```

The [block-level table](output/recorded/per_block.csv) records stimulus, subject, run, block, method, and retrieval rank. The [summary](output/recorded/summary.json) reports subject-level and aggregate metrics, selected ridge strengths, validation IDs, and paired stimulus-bootstrap intervals.

## Repository contents

| Path | Contents |
| --- | --- |
| [`code/`](code) | Simulation, training, retrieval, evaluation, and figure generation |
| [`paper/`](paper) | Manuscript source and bibliography using the CVPR LaTeX template |
| [`output/`](output) | Tables, figures, experiment settings, and per-sample results |
| [`tests/`](tests) | Checks for stimulus splitting, normalization, and the diffusion objective and sampler |

The manuscript PDF includes the recorded-fMRI and covariance results in a supplement. The LaTeX source integrates both analyses into the main text. Build the manuscript from the archived tables and figures with a working LaTeX installation.

```bash
cd paper
latexmk -pdf main.tex
```

`tectonic main.tex` is an alternative when its TeX resource bundle is available. To inspect or redraw the shape tables and curves from a completed run, use `python code/simulation_report.py runs/shape` and `python code/study_report.py runs/shape-study` from the repository root.

### NSD reconstruction extension

The code also provides an evaluation protocol for single-response image reconstruction on the Natural Scenes Dataset (NSD). It uses subject 01, sessions 01–40, and the released GLMdenoise ridge betas. The pipeline predicts a projected CLIP embedding and synthesizes an image with a frozen Kandinsky 2.2 decoder. This extension requires the released data and pretrained weights. A CUDA GPU is recommended. See the protocol in the [manuscript source](paper/main.tex) and the entry points [`prepare_nsd.py`](code/prepare_nsd.py), [`train.py`](code/train.py), [`reconstruct.py`](code/reconstruct.py), and [`evaluate.py`](code/evaluate.py).

## Citation

```bibtex
@misc{liu2026repeatconsistency,
  author = {Liu, Junwei},
  title  = {What Does Repeat Consistency Preserve? A Study of Single-Presentation Visual Decoding},
  year   = {2026},
  url    = {https://github.com/Vermouthsaaa/repeat-consistency-fmri-decoding}
}
```

For the recorded-fMRI data and feature release, cite [Shen et al., *PLOS Computational Biology*, 2019](https://doi.org/10.1371/journal.pcbi.1006633) and the [associated dataset](https://doi.org/10.6084/m9.figshare.7033577.v16).
