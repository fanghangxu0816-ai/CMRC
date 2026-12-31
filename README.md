# CMRC: Consistent Multi-level Representation Calibration for Cross-Domain Zero-Shot Anomaly Detection

Hangxu Fang, Gui Wang, Jinjian Wu, Liyan An, Wanglong Lu, Hanli Zhao

Official PyTorch implementation of our [Neurocomputing](https://doi.org/10.1016/j.neucom.2026.135866) paper. &nbsp; [[arXiv]](https://arxiv.org/abs/2612.16016) &nbsp; [[PDF]](https://arxiv.org/pdf/2612.16016)

We select the anomaly thresholds on VisA and use them unchanged on new datasets. To keep scores comparable across domains, CMRC recalibrates CLIP patch features, learns prototypes of normal images and adapts text prompts to unseen categories.

![Anomaly maps and score distributions for Bayes-PFL, AdaptCLIP, VisualAD and CMRC](./cmrc.png)

*The dashed black line marks the threshold chosen on VisA. The orange line marks the threshold that maximizes F1 on DTD-Synthetic. For CMRC (right), the two nearly coincide.*

## Requirements

We use Python 3.12, PyTorch 2.6.0 and torchvision 0.21.0 with CUDA.

```bash
git clone https://github.com/fanghangxu0816-ai/CMRC.git
cd CMRC
pip install -r requirements.txt
```

## Data preparation

For the VisA → MVTec AD experiment, download [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar), [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and the OpenAI CLIP weights [ViT-L/14@336px](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt). Arrange them as follows.

```text
data/
  visa/
    split_csv/1cls.csv
    candle/
    ...
  mvtec/
    bottle/
      test/
      ground_truth/
    ...
weights/
  ViT-L-14-336px.pt
```

Run these commands once to generate `data/meta_visa.json` and `data/meta_mvtec.json`. Skip this step if you already have the [Bayes-PFL metadata](docs/implementation.md#manifests).

```bash
python prepare.py data visa
python prepare.py data mvtec
```

## Training

We train on 80% of the labeled VisA test split and use the remaining 20% for validation. The training settings are in [configs/experiment.json](configs/experiment.json).

```bash
python train.py --train_data_path data \
    --pretrained_path weights/ViT-L-14-336px.pt \
    --save_path runs/visa --seed 222 --split_seed 42
```

## Testing

To test on MVTec AD, keep `split.json` next to the checkpoint. If training ended before Stage II, use `best_stage1.pth` instead.

```bash
python evaluate.py --checkpoint runs/visa/best_stage2.pth \
    --weights weights/ViT-L-14-336px.pt \
    --source-root data --target-root data --target mvtec \
    --fusion paper --output runs/visa/mvtec
```

In `runs/visa/mvtec/metrics.json`, `results` reports two F1 scores. `f1` uses the image and pixel thresholds selected on VisA. `f1max` uses the best thresholds on MVTec AD.

To train once and evaluate both text-only and fused scores, use the [shell script](scripts/visa_to_mvtec.sh) with a fresh output directory.

```bash
bash scripts/visa_to_mvtec.sh data weights/ViT-L-14-336px.pt runs/visa_222
```

See the [usage guide](docs/implementation.md) for other datasets and evaluation options.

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

## Acknowledgements

Our code is based on [Bayes-PFL](https://github.com/xiaozhen228/Bayes-PFL) and [CLIP](https://github.com/openai/CLIP). We thank the authors for sharing their code. See [THIRD_PARTY.md](THIRD_PARTY.md) for details.
