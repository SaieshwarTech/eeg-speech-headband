"""Test the decoder on 12 synthetic users. Writes results/*.csv.

Each virtual user has 18 training and 36 test selections. The P300 size is an
assumption, so these results check the software, not the device.
"""
import csv
from pathlib import Path
import numpy as np
from headband import MAX_PASSES, SOA, WORDS
from headband.decoder import Decoder, choose
from headband.synth import make_session

OUT = Path(__file__).resolve().parents[1] / "results"
LEVELS = {"weak": 2.0, "medium": 4.0, "strong": 6.0}  # P300 size, microvolts
USERS, PASS_TIME = 12, len(WORDS) * SOA


def main():
    OUT.mkdir(exist_ok=True)
    fixed, dynamic = [], []
    for li, (level, uv) in enumerate(LEVELS.items()):
        for u in range(USERS):
            person = 1000 * (li + 1) + u
            train = make_session(18, uv, person, session=1)
            test = make_session(36, uv, person, session=2)
            for calibrate in (False, True):
                ev = Decoder(calibrate).fit(train).evidence(test)
                got = [choose(e) for e in ev]
                c = np.mean([w == t for (w, _), t in zip(got, test["target"])])
                quiet = np.mean([w is None for w, _ in got])
                passes = np.mean([n for _, n in got])
                dynamic.append([level, u, int(calibrate), c, 1 - c - quiet, quiet,
                                passes, passes * PASS_TIME])
            # Calibration rescales evidence, so it cannot change fixed-pass accuracy.
            right = ev.argmax(axis=2) == test["target"][:, None]
            fixed += [[level, u, n + 1, (n + 1) * PASS_TIME, right[:, n].mean()]
                      for n in range(MAX_PASSES)]
    write("decoder_fixed.csv", ["level", "user", "passes", "seconds", "accuracy"], fixed)
    write("decoder_dynamic.csv", ["level", "user", "calibrated", "correct", "wrong", "silent",
                                  "mean_passes", "mean_seconds"], dynamic)
    for level in LEVELS:
        a = np.array([[r[2], r[4]] for r in fixed if r[0] == level])
        print(level, "accuracy after 3/6/10 passes:",
              [round(float(a[a[:, 0] == n, 1].mean()), 3) for n in (3, 6, 10)])
        for cal in (0, 1):
            d = np.array([r[3:] for r in dynamic if r[0] == level and r[2] == cal]).mean(axis=0)
            print("   calibrated" if cal else "   raw", "correct/wrong/silent/passes/seconds:",
                  d.round(3).tolist())


def write(name, head, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([[round(v, 4) if isinstance(v, float) else v for v in r] for r in rows])


if __name__ == "__main__":
    main()
