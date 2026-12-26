"""Single-highlight test on real EEG from eight people with ALS (BNCI 2014-008).

Needs `pip install moabb` and internet access: MOABB downloads the recordings
from their official source. They are not copied into this repository because
their licence does not allow it. Uses the same classifier as the headband
decoder and reports the area under the ROC curve (0.5 = guessing).
"""
import argparse
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer


def flatten(x):
    n, c, t = x.shape
    t -= t % 10
    return x[:, :, :t].reshape(n, c, t // 10, 10).mean(axis=3).reshape(n, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="check the script without a download")
    args = ap.parse_args()
    from moabb.paradigms import P300
    if args.fake:
        from moabb.datasets.fake import FakeDataset
        data = FakeDataset(["Target", "NonTarget"], n_sessions=1, n_runs=1,
                           n_subjects=2, paradigm="p300")
    else:
        from moabb.datasets import BNCI2014_008
        data = BNCI2014_008()
    paradigm = P300(fmin=0.5, fmax=15, tmin=0, tmax=0.8, resample=250)
    for s in data.subject_list:
        x, y, _ = paradigm.get_data(data, subjects=[s])
        clf = make_pipeline(FunctionTransformer(flatten),
                            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        cv = StratifiedKFold(5, shuffle=False)
        auc = cross_val_score(clf, x * 1e6, y == "Target", cv=cv, scoring="roc_auc")
        print(f"subject {s}: AUC {auc.mean():.3f}")


if __name__ == "__main__":
    main()
