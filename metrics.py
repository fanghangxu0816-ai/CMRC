"""Binary metrics on raw anomaly scores. Thresholds use the >= convention."""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def image_metrics(labels, scores, threshold=None):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Missing or non-finite predictions")
    result = dict(auroc=None, ap=None, f1max=None)
    if np.unique(labels).size == 2:
        p, r, t = precision_recall_curve(labels, scores)
        f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
        if threshold is None:
            threshold = float(t[np.argmax(f)])
        result.update(
            auroc=float(roc_auc_score(labels, scores)),
            ap=float(average_precision_score(labels, scores)),
            f1max=float(f.max()),
        )
    if threshold is not None:
        result.update(
            threshold=float(threshold),
            f1=float(f1_score(labels, scores >= threshold, zero_division=0)),
        )
    return result


class PixelMetrics:
    """Accumulate two fixed-size histograms. No image-wise min/max normalization."""

    bins = 65536

    def __init__(self):
        self.counts = np.zeros((2, self.bins), dtype=np.int64)

    def add(self, labels, scores):
        scores = np.asarray(scores, dtype=np.float64).ravel()
        if not np.isfinite(scores).all():
            raise ValueError("Invalid anomaly map")
        ids = np.minimum(self.bins - 1, (scores.clip(0, 1) * self.bins).astype(np.int64))
        ids += (np.asarray(labels).ravel() > 0.5).astype(np.int64) * self.bins
        self.counts += np.bincount(ids, minlength=2 * self.bins).reshape(2, -1)

    def report(self, threshold=None):
        fp, tp = self.counts[:, ::-1].cumsum(axis=1)
        positives, negatives = tp[-1], fp[-1]
        f = 2 * tp / np.maximum(tp + fp + positives, 1)
        result = dict(auroc=None, ap=None, f1max=None)
        if positives and negatives:
            tpr, fpr = tp / positives, fp / negatives
            ap = np.sum(np.diff(tpr, prepend=0) * tp / np.maximum(tp + fp, 1))
            auc = np.sum(np.diff(fpr, prepend=0) * (tpr + np.r_[0, tpr[:-1]]) * 0.5)
            result.update(auroc=float(auc), ap=float(ap), f1max=float(f.max()))
            if threshold is None:
                threshold = (self.bins - 1 - int(np.argmax(f))) / self.bins
        if threshold is not None:
            result.update(
                threshold=threshold, f1=float(f[self.bins - 1 - int(threshold * self.bins)])
            )
        return result
