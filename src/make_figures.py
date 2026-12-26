"""Draw the paper's charts from results/*.csv and one synthetic session."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from headband import CHANNELS, FS, WORDS
from headband.decoder import clean, BLINK_UV
from headband.schedule import highlight_order
from headband.synth import make_session

ROOT = Path(__file__).resolve().parents[1]
OUT, RES = ROOT / "docs" / "figures", ROOT / "results"
TEAL, ORANGE, BLUE, GREY = "#1f7a76", "#d9711a", "#3767b0", "#8a9699"
LEVELS = [("strong", TEAL, "o", "6 µV"), ("medium", ORANGE, "s", "4 µV"), ("weak", BLUE, "^", "2 µV")]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#dfe5e5",
                     "axes.axisbelow": True, "savefig.dpi": 400, "savefig.bbox": "tight"})


def signal_path():
    fig, ax = plt.subplots(figsize=(3.4, 2.15)); ax.axis("off"); ax.set(xlim=(0, 102), ylim=(0, 62))
    boxes = [("1. Sensors", "eight, dry contact"), ("2. Amplifier", "in the rear pod"),
             ("3. Radio link", "no head cable"), ("4. Clean", "filter, reject blinks"),
             ("5. Classify", "score highlights"), ("6. Decide", "speak or stay silent")]
    pos = [(0, 36), (35.5, 36), (71, 36), (71, 4), (35.5, 4), (0, 4)]
    fills = ["#fbe6d3", "#dcefed", "#dcefed", "#dde7f5", "#dde7f5", "#1f7a76"]
    for (a, b), (x, y), c in zip(boxes, pos, fills):
        ink = "white" if c == TEAL else "#12363a"
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), 31, 20, boxstyle="round,pad=0,rounding_size=2",
                                                       fc=c, ec=TEAL, lw=.8))
        ax.text(x + 15.5, y + 12.6, a, ha="center", va="center", weight="bold", size=7.4, color=ink)
        ax.text(x + 15.5, y + 6.4, b, ha="center", va="center", size=7, color=ink)
    ar = dict(arrowstyle="-|>", color="#12363a", lw=.9, shrinkA=0, shrinkB=0)
    for p, q in [((31, 46), (35.5, 46)), ((66.5, 46), (71, 46)), ((86.5, 36), (86.5, 24)),
                 ((71, 14), (66.5, 14)), ((35.5, 14), (31, 14))]:
        ax.annotate("", q, p, arrowprops=ar)
    ax.text(0, 59.5, "Headband", size=7.5, color=TEAL, weight="bold"); ax.text(0, 27, "Tabletop unit", size=7.5, color=TEAL, weight="bold")
    fig.savefig(OUT / "signal_path.png"); plt.close(fig)


def timing():
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 3.5), height_ratios=[1, 1.15])
    t, w = highlight_order(2, np.random.default_rng(4))
    for ti, wi in zip(t, w):
        a.barh(wi, 0.42, left=ti, height=.62, color=ORANGE if WORDS[wi] == "WATER" else "#b9d8d5")
    a.axvline(3, color="#12363a", lw=.8, ls="--"); a.set_yticks(range(6), WORDS, fontsize=7.5); a.invert_yaxis()
    a.set(xlabel="Time (s)", xlim=(0, 6)); a.grid(axis="y", visible=False)
    a.set_title("(a) Two passes; the user attends to WATER", size=8.5, loc="left")
    s = make_session(18, 6.0, 3000, session=1); x = clean(s["eeg"]); m = int(.8 * FS)
    ep = np.stack([x[:, i:i + m] for i in s["onset"]]); ok = np.ptp(ep[:, :2], axis=2).max(axis=1) < BLINK_UV
    y = s["word"] == s["target"][s["trial"]]; ch = CHANNELS.index("C2"); ms = np.arange(m) / FS * 1000
    b.plot(ms, ep[ok & y, ch].mean(0), color=ORANGE, lw=1.6); b.plot(ms, ep[ok & ~y, ch].mean(0), color=TEAL, lw=1.4)
    k = ep[ok & y, ch].mean(0).argmax()
    b.annotate("attended word", (ms[k], ep[ok & y, ch].mean(0)[k]), (ms[k] + 110, ep[ok & y, ch].mean(0)[k] * .93), color=ORANGE, size=8)
    b.text(560, .45, "other words", color=TEAL, size=8)
    b.axhline(0, color=GREY, lw=.6); b.set(xlabel="Time after highlight (ms)", ylabel="Mean signal (µV)", xlim=(0, 800))
    b.set_title("(b) Average synthetic response, sensor C2", size=8.5, loc="left")
    fig.tight_layout(h_pad=1); fig.savefig(OUT / "timing.png"); plt.close(fig)


def accuracy():
    d = pd.read_csv(RES / "decoder_fixed.csv"); fig, ax = plt.subplots(figsize=(3.4, 2.35))
    for lv, c, mk, lab in LEVELS:
        g = d[d.level == lv].groupby("passes").accuracy; m, ci = g.mean() * 100, g.std() / 12 ** .5 * 2.201 * 100
        ax.fill_between(m.index, m - ci, m + ci, color=c, alpha=.16, lw=0); ax.plot(m.index, m, color=c, marker=mk, ms=4, lw=1.4)
        ax.text(10.25, m.iloc[-1], f"{lv}\n({lab})", color=c, va="center", size=8)
    ax.axhline(100 / 6, color=GREY, ls="--", lw=.9); ax.text(1, 10.2, "guessing, 16.7%", color="#5d696c", size=7.5)
    ax.set(xlabel="Passes (3 s each)", ylabel="Correct words (%)", ylim=(0, 100), xlim=(.7, 10.1), xticks=range(1, 11))
    fig.savefig(OUT / "accuracy.png"); plt.close(fig)


def calibration():
    d = pd.read_csv(RES / "decoder_dynamic.csv").groupby(["level", "calibrated"]).mean(numeric_only=True) * 100
    fig, ax = plt.subplots(figsize=(3.4, 2.5)); y, ticks = 0, []
    for lv, *_ in LEVELS:
        for cal in (0, 1):
            left = 0
            for k, c, ink in (("correct", TEAL, "white"), ("wrong", ORANGE, "white"), ("silent", "#d5dcdd", "#27383b")):
                v = d.loc[(lv, cal), k]; ax.barh(y, v, left=left, color=c, height=.78, edgecolor="white", lw=.8)
                if v >= 5.5: ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", color=ink, size=8)
                left += v
            ticks.append((y, f"{lv}, {'calibrated' if cal else 'raw'}")); y += 1
        y += .45
    ax.set_yticks(*zip(*ticks), fontsize=8); ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set(xlabel="Share of selections (%)", xlim=(0, 100))
    h = [matplotlib.patches.Patch(color=c, label=l) for c, l in ((TEAL, "correct"), (ORANGE, "wrong"), ("#d5dcdd", "silent"))]
    ax.legend(handles=h, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.42, 1), fontsize=8)
    fig.savefig(OUT / "calibration.png"); plt.close(fig)


def rate():
    p = np.linspace(.55, .99, 200); fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for (n, c, ls) in ((10, BLUE, "-."), (6, ORANGE, "--"), (3, TEAL, "-")):
        ax.plot(p * 100, 3 * n / (2 * p - 1), color=c, ls=ls, lw=1.5, label=f"{n} passes ({3*n} s)")
    ax.plot(80, 30, "o", color="#12363a", ms=4.5); ax.annotate("80%, 30 s", (80, 30), (84, 66), size=8, arrowprops=dict(arrowstyle="-", lw=.7))
    ax.set(xlabel="Selection accuracy (%)", ylabel="Time per correct word (s)", ylim=(0, 150), xlim=(55, 100)); ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "rate.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (signal_path, timing, accuracy, calibration, rate): f()
