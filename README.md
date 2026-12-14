# What Does Repeat Consistency Preserve?

作者　刘俊玮（Junwei Liu），北京邮电大学（Beijing University of Posts and Telecommunications）

邮箱　[2026111218@bupt.cn](mailto:2026111218@bupt.cn)

代码仓库　[repeat-consistency-fmri-decoding](https://github.com/Vermouthsaaa/repeat-consistency-fmri-decoding)

`paper.pdf` 是提交稿，最后一页汇总新增的真实 fMRI 检索和协方差实验。`paper/` 是合并这些结果后的 LaTeX 源码。`output/` 保存稿件所用图表、逐样本指标和汇总。所有 Python 依赖集中在 `requirements.txt`。自然照片重建使用模拟响应，真实 fMRI 数据用于图像特征检索。

## 复现

在解包后的根目录使用 Python 3.10–3.12。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python code/run_simulation.py --output runs/simulation
python code/run_study.py --anchor runs/simulation --output runs/study
```

自然照片实验使用 [Imagenette v2 160px](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz) 和 [CLIP ViT-B/32 uint8 ONNX](https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_uint8.onnx)。下载至本地后运行以下命令。

```bash
python code/run_natural_simulation.py --imagenette data/imagenette2-160.tgz \
  --clip-model data/vision_model_uint8.onnx --output runs/natural
python code/run_covariance_simulation.py --imagenette data/imagenette2-160.tgz \
  --output runs/covariance
```

实测 fMRI 使用 [Shen 等人公开的 Figshare 数据](https://doi.org/10.6084/m9.figshare.7033577.v16)。将对应文件下载到 `data/recorded/`，用下表中的本地文件名保存。公开文件 API 采用 `https://api.figshare.com/v2/file/download/<ID>`。

| 本地文件名 | Figshare 文件 ID |
|---|---:|
| `sub-01-train.h5` | 14830643 |
| `sub-01-test.h5` | 14830631 |
| `sub-02-train.h5` | 14830712 |
| `sub-02-test.h5` | 14830697 |
| `sub-03-train.h5` | 14830862 |
| `sub-03-test.h5` | 14830856 |
| `train_pool5.zip` | 24603722 |
| `test_pool5.zip` | 24606695 |

```bash
python code/evaluate_recorded_fmri.py --data data/recorded --output runs/recorded
```

如需重编译报告，从 `paper/` 运行 `latexmk -pdf main.tex` 或 `tectonic main.tex`。附录的 NSD 重建方案提供入口脚本。正文没有用于报告该方案的实测重建分数。
