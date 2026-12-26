"""Filter, cut out responses, classify, and decide when to speak."""
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from . import FS, MAX_PASSES, WORDS

BLINK_UV = 60.0  # forehead swing after filtering that marks a blink


def clean(eeg):
    b, a = iirnotch(50, 30, FS)
    return sosfiltfilt(butter(2, [0.5, 15], "band", fs=FS, output="sos"),
                       filtfilt(b, a, eeg, axis=1), axis=1)


def features(s):
    """One row per highlight: 0.8 s of signal averaged into 40 ms steps."""
    x, m, step = clean(s["eeg"]), int(0.8 * FS), 10
    ep = np.stack([x[:, i:i + m] for i in s["onset"]])
    ok = np.ptp(ep[:, :2], axis=2).max(axis=1) < BLINK_UV
    ep = ep.reshape(len(ep), ep.shape[1], m // step, step).mean(axis=3)
    return ep.reshape(len(ep), -1), ok


def _lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5])


def _sum_by_word(s, llr):
    """Add up the evidence, shape (selections, passes, words)."""
    n, w = len(s["target"]), len(WORDS)
    out = np.zeros((n, len(llr) // (n * w), w))
    for k in range(n):
        i = np.flatnonzero(s["trial"] == k)
        out[k, np.arange(len(i)) // w, s["word"][i]] = llr[i]
    return out.cumsum(axis=1)


class Decoder:
    """Linear classifier plus one calibration number, `scale`.

    Neighbouring responses overlap and share noise, so adding their raw
    evidence makes the decoder overconfident. `scale` shrinks the evidence to
    match how often held-out TRAINING selections were right.
    """

    def __init__(self, calibrate=True):
        self.calibrate, self.scale = calibrate, 1.0

    def fit(self, s, folds=6):
        x, ok = features(s)
        y = s["word"] == s["target"][s["trial"]]
        self.lda = _lda().fit(x[ok], y[ok])
        if self.calibrate:
            llr, fold = np.zeros(len(y)), s["trial"] % folds
            for f in range(folds):
                tr = ok & (fold != f)
                llr[fold == f] = _lda().fit(x[tr], y[tr]).decision_function(x[fold == f])
            ev = _sum_by_word(s, np.where(ok, llr, 0.0))
            grid = np.geomspace(0.02, 2, 60)
            self.scale = max(grid, key=lambda g: self._fit_score(g * ev, s["target"]))
        return self

    @staticmethod
    def _fit_score(ev, target):
        e = ev - ev.max(axis=2, keepdims=True)
        logp = e - np.log(np.exp(e).sum(axis=2, keepdims=True))
        return logp[np.arange(len(target)), :, target].mean()

    def evidence(self, s):
        """Summed, calibrated evidence. Highlights spoiled by blinks add nothing."""
        x, ok = features(s)
        llr = np.where(ok, self.lda.decision_function(x), 0.0)
        return self.scale * _sum_by_word(s, llr)


def choose(evidence, threshold=0.90, max_passes=MAX_PASSES):
    """Return (word index or None, passes used) for one selection."""
    for n, e in enumerate(evidence[:max_passes], 1):
        p = np.exp(e - e.max())
        p /= p.sum()
        if p.max() >= threshold:
            return int(p.argmax()), n
    return None, min(len(evidence), max_passes)
