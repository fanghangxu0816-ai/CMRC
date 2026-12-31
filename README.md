# CMRC: Consistent Multi-level Representation Calibration for Cross-Domain Zero-Shot Anomaly Detection

Hangxu Fang, Gui Wang, Jinjian Wu, Liyan An, Wanglong Lu, Hanli Zhao

Official PyTorch implementation of CMRC, published in [Neurocomputing](https://doi.org/10.1016/j.neucom.2026.135866).

[[arXiv]](https://arxiv.org/abs/2612.16016) [[PDF]](https://arxiv.org/pdf/2612.16016) [[BibTeX]](#bibtex)

CMRC calibrates CLIP features and text prompts so we can reuse the image and pixel thresholds selected on VisA when testing on unseen categories. The plots below compare the threshold selected on VisA (black) with the threshold that gives the best F1 on DTD-Synthetic (orange).

![Anomaly localization and threshold transfer with Bayes-PFL, AdaptCLIP, VisualAD and CMRC](./cmrc.png)

## Requirements

Python 3.12, PyTorch 2.6.0 and torchvision 0.21.0 with CUDA.

```bash
git clone https://github.com/fanghangxu0816-ai/CMRC.git
cd CMRC
pip install -r requirements.txt
```

## Training and testing

Download [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar), [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and the OpenAI CLIP weights [ViT-L/14@336px](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt). Place the files in the following directories.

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

Prepare the datasets once.

```bash
python prepare.py data visa
python prepare.py data mvtec
```

Train on VisA and test on MVTec AD.

```bash
bash scripts/visa_to_mvtec.sh data weights/ViT-L-14-336px.pt runs/visa
```

Checkpoints and test results are saved under `runs/visa/`.

## BibTeX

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

We thank the authors of [Bayes-PFL](https://github.com/xiaozhen228/Bayes-PFL) and [CLIP](https://github.com/openai/CLIP) for sharing their code.
