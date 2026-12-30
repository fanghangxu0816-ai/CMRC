# CMRC usage guide

## Module guide

| Component | Entry point | Role |
| --- | --- | --- |
| Frozen image and text encoders | `models/model_CLIP.py`, `models/transformer.py` | CLIP with intermediate token extraction |
| Prompt flow and alignment | `models/VPB.py`, `models/PFL.py`, `models/flows.py` | Prompt sampling, RCA and image head |
| SRC | `models/freq_resgate_advanced.py` | Spectral gate and two Fast-Mamba blocks per scale |
| DPRM | `models/anomaly_prototype_memory.py` | Sparse coding and global and class-specific banks |
| SRPC | `models/class_adaptive_prompting.py` | Class offsets, text retrieval and difficulty modulation |
| Validation | `models/evaluate.py` | Per-class AP for the stage controller |
| Transfer evaluation | `evaluate.py`, `metrics.py` | Held-out source thresholds and pooled target metrics |

## Configuration and checkpoints

Use `configs/experiment.json` for training settings and `configs/ViT-L-14-336.json` for the encoder dimensions. The default configuration uses a 518 × 518 input, token layers 6, 12, 18 and 24, three prompt templates, one sample per template for training and ten for inference.

The split seed controls the 80/20 partition. The training seed controls model initialization and sampling. The loader groups records by class and anomaly label, sorts their paths, and shuffles each group with the specified split seed. The generated `split.json` contains the relative paths for both subsets. Keep the same files and labels when reloading a checkpoint.

The Stage I controller monitors mean per-class pixel AP. Three consecutive epochs without improvement trigger Stage II, which monitors mean per-class image AP and stops after three epochs without improvement. The supplied budget is 30 epochs. Checkpoint names include the epoch and stage. Each stage also writes a best checkpoint.

Use a fresh output directory for a new training run. Always supply the same pretrained CLIP weights at evaluation. The checkpoint omits the frozen backbone. The standalone evaluator expects a checkpoint written by the packaged training script.

## Manifests

A manifest lives at `ROOT/meta_DATASET.json`. Entries use paths relative to ROOT. This abbreviated example shows one normal image and one defect.

```json
{
  "test": {
    "bottle": [
      {"cls_name":"bottle", "img_path":"mvtec/bottle/test/good/000.png", "mask_path":"", "anomaly":0},
      {"cls_name":"bottle", "img_path":"mvtec/bottle/test/broken/000.png", "mask_path":"mvtec/bottle/ground_truth/broken/000_mask.png", "anomaly":1}
    ]
  }
}
```

The native VisA reader expects the columns `object,split,label,image,mask` and indexes the labeled test rows. The folder reader accepts `CLASS/test/DEFECT/IMAGE` and searches `CLASS/ground_truth/DEFECT/` for a corresponding mask. Good images use a blank mask. Each source class and label stratum needs at least two images. For a different directory name use `python prepare.py data visa --folder VisA_20220922`. Existing manifests with additional fields are supported. Image-only target names are `HeadCT`, `BrainMRI` and `Br35H`. Those targets skip pixel reporting.

## Evaluation options

For another target dataset, put a compatible manifest in its own root, change `--target-root` and pass the suffix of its manifest name as `--target`. For example, `meta_KSDD2.json` uses `--target KSDD2`. Give each run and fusion mode a separate `--output` directory.

| CSV field | Meaning |
| --- | --- |
| image, class, label | Relative path, class name and binary ground truth |
| text | Mean abnormal posterior over prompt instances |
| dprm | Prototype anomaly score |
| peak | Maximum of the mean anomaly map |
| score | Final image score for the selected fusion mode |

For CPU testing use `bash scripts/smoke.sh`. To select a single GPU, set `CUDA_VISIBLE_DEVICES` before calling the training or evaluation script. Use `python train.py --help` and `python evaluate.py --help` to see all supported arguments.
