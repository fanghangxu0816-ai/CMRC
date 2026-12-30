# Upstream software

- [Bayes-PFL](https://github.com/xiaozhen228/Bayes-PFL), Qu et al., CVPR 2025. The prompt-flow implementation, RCA, loss functions, backbone adapters, and portions of the training loop derive from this codebase. Its README specifies MIT terms. See [Bayes-PFL notice](licenses/Bayes-PFL.txt).
- [OpenAI CLIP](https://github.com/openai/CLIP). The tokenizer, vision and text encoders, and model loader include adapted code. See [CLIP license](licenses/CLIP.txt).
- [OpenCLIP](https://github.com/mlfoundations/open_clip). Positional embedding resizing and model settings draw from OpenCLIP. The tokenizer reads the BPE resource from the installed distribution. See [OpenCLIP license](licenses/OpenCLIP.txt).
- [PyTorch](https://github.com/pytorch/pytorch). Attention and tensor utilities include code adapted from PyTorch. See [PyTorch license](licenses/PyTorch.txt).

These notices cover upstream components. No project-wide license has been selected for the CMRC contributions. Obtain datasets and pretrained weights separately from their respective providers.
