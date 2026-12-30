import collections.abc
from itertools import repeat

import torch


def log_normal_dist(x, mean=0, logvar=None, dim=1):
    # 1) 确保 mean 是 Tensor，且在 x.device
    if not torch.is_tensor(mean):
        mean = torch.zeros_like(x)
    else:
        mean = mean.to(x.device)
    # 2) 确保 logvar 在 x.device
    if torch.is_tensor(logvar) and logvar.device != x.device:
        logvar = logvar.to(x.device)
    # 3) 计算 log p(z) = -0.5 * [ logvar + (x-mean)^2 / exp(logvar) ]
    log_norm = -0.5 * (logvar + (x - mean).pow(2) * logvar.exp().reciprocal())
    return log_norm.sum(dim)


# From PyTorch internals
def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable):
            return x
        return tuple(repeat(x, n))

    return parse


to_1tuple = _ntuple(1)
to_2tuple = _ntuple(2)
