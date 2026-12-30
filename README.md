# CMRC

**Consistent Multi-level Representation Calibration for Cross-Domain Zero-Shot Anomaly Detection**

Hangxu Fang, Gui Wang, Jinjian Wu, Liyan An, Wanglong Lu, Hanli Zhao  
[Neurocomputing · DOI 10.1016/j.neucom.2026.135866](https://doi.org/10.1016/j.neucom.2026.135866) · [Usage guide](docs/implementation.md) · [Citation](CITATION.cff)

CMRC studies whether a threshold chosen on labeled source images still works when the product category changes. This repository trains on VisA, sets separate image and pixel thresholds on held-out VisA examples and applies both to a target dataset such as MVTec AD.

The included workflow runs VisA → MVTec AD. It supports text-only scoring and three-component fusion. CPU tests use a synthetic fixture. Full benchmark training requires separate data and pretrained weights.

## Installation

Use Python 3.12 and a fresh environment. The synthetic test runs on CPU. Training ViT-L/14 at 518 px is intended for a CUDA machine. Install a matching PyTorch 2.6.0 and torchvision 0.21.0 build for that machine first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash scripts/smoke.sh
```

The smoke test creates random weights and synthetic images in a temporary directory, trains a small model, reloads a checkpoint, and checks the source thresholds and the fused target scores. It requires no benchmark images or pretrained weights. Its scores have no scientific meaning.

## Data and pretrained model

1. Obtain [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) and [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) from their providers. Place the extracted class directories under `data/visa/` and `data/mvtec/`. For native VisA, keep `data/visa/split_csv/1cls.csv` alongside the class directories. For MVTec AD, a typical image is `data/mvtec/bottle/test/good/000.png`.
2. Place the trusted [OpenAI ViT-L/14@336px weights](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt) at `weights/ViT-L-14-336px.pt`. The tokenizer uses the BPE vocabulary installed with OpenCLIP.
3. Build the manifests. Skip the first two commands if you already have compatible Bayes-PFL manifests. The indexer leaves images in place and refuses to overwrite an existing manifest.

```bash
python prepare.py data visa
python prepare.py data mvtec
python data.py data visa
python data.py data mvtec
```

The input key `test` follows Bayes-PFL's labeled source-pool convention. The VisA pool includes normal and anomalous images. Training uses a stratified 80% subset, with 20% reserved for validation. MVTec AD labels are used only for target metrics. The [data notes](docs/implementation.md#manifests) describe alternate layouts.

## Train and evaluate

Run training and both evaluation modes from the repository root. Use a new run directory for each experiment.

```bash
bash scripts/visa_to_mvtec.sh data weights/ViT-L-14-336px.pt runs/visa_222
```

The script selects the best Stage II checkpoint if available, otherwise the best Stage I checkpoint. Results go to `mvtec_text/` and `mvtec_paper/` beneath the run directory. Each contains source and target prediction CSVs and a metrics JSON file. Both modes use the same checkpoint and split.

To run individual steps, use the following commands. Keep `split.json` next to the checkpoint.

```bash
python train.py --train_data_path data --pretrained_path weights/ViT-L-14-336px.pt \
  --save_path runs/experiment --seed 222 --split_seed 42

python evaluate.py --checkpoint runs/experiment/best_stage1.pth \
  --weights weights/ViT-L-14-336px.pt --source-root data --target-root data \
  --target mvtec --fusion paper --output runs/experiment/stage1_mvtec
```

The [configuration](configs/experiment.json) controls prompt counts, learning rates, prototype settings and the training budget. Evaluation uses ten samples per prompt. With `--fusion text`, the image score is the text posterior. With `--fusion paper`, it is `0.8 * text + 0.1 * dprm + 0.1 * peak`. Both use the same pixel map. The default `--fusion checkpoint` reads the training configuration, which uses text-only scoring in the supplied preset.

### Reading the results

- `validation` records the thresholds selected on the source validation split. In `results`, `f1` uses those exact thresholds and `f1max` is a post-hoc upper bound using target labels.
- Scores are fractions in [0, 1]. The evaluator pools samples across classes. It computes exact image metrics and approximates pixel metrics using 65,536 fixed bins to limit memory use. Undefined ranking metrics are written as `null`.
- `source.csv` and `target.csv` retain the three component scores for every image. Do not commit these files, image paths, datasets or weights.

## Citation

```bibtex
@article{fang2027cmrc,
  title   = {{CMRC}: Consistent multi-level representation calibration for cross-domain zero-shot anomaly detection},
  author  = {Fang, Hangxu and Wang, Gui and Wu, Jinjian and An, Liyan and Lu, Wanglong and Zhao, Hanli},
  journal = {Neurocomputing},
  volume  = {715},
  pages   = {135866},
  year    = {2027},
  doi     = {10.1016/j.neucom.2026.135866}
}
```

This project builds on [Bayes-PFL](https://github.com/xiaozhen228/Bayes-PFL) and [OpenAI CLIP](https://github.com/openai/CLIP). Please cite their work when relevant. See [third-party notices](THIRD_PARTY.md) for attribution and licensing status.
