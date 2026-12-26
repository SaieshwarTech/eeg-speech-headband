# EEG speech headband

A concept for people who cannot speak or move: a headband with eight dry EEG sensors, and a tabletop unit that says the chosen word out loud.

![Headband on a display head beside the tabletop unit](docs/media/cover.jpg)

> **Concept only. Do not build or wear this as it is.** No hardware has been built and no person has been recorded. A review found five safety hazards that are still in the 3D model: see [Safety](#safety).

**Author:** Saieshwar Malkarnekar ([saieshwardev@gmail.com](mailto:saieshwardev@gmail.com))

[Read the paper (PDF)](<paper/EEG speech headband research paper.pdf>) · [Watch the 24-second video](docs/media/demo.mp4)

## How it works

![Six steps from sensors to speech](docs/figures/signal_path.png)

1. The screen lights up six words one at a time: YES, NO, HELP, PAIN, WATER, TOILET.
2. The user looks at the word they need. About 300 ms after it lights up, the brain gives a small response called the P300.
3. The decoder adds up the evidence for each word and speaks when it is at least 90% sure. If it is not sure after 30 seconds, it stays silent.

It does **not** read thoughts. It detects which highlighted word a person is attending to. Words light up at most twice a second to reduce seizure risk.

## Results on synthetic EEG

These numbers come from **computer-generated signals**, not from people. The P300 sizes are assumptions. They show that the software works, not that the device does.

| Assumed P300 size | Accuracy, 18 s | Accuracy, 30 s | Wrong words, raw early stopping | Wrong words, calibrated | Silent, calibrated |
|---|---|---|---|---|---|
| Strong, 6 µV | 70.6% | 86.3% | 30.8% | 6.5% | 32.9% |
| Medium, 4 µV | 49.3% | 59.3% | 37.0% | 2.5% | 90.7% |
| Weak, 2 µV | 23.6% | 31.7% | 48.6% | 0% | 100% |

The main finding: without calibration the decoder is overconfident and says the wrong word too often. Calibration mostly fixes that, but the unit then stays silent more often.

![Accuracy against number of passes](docs/figures/accuracy.png)

## Run it

Needs Python 3.10 or later.

```bash
pip install -r requirements.txt
cd src
python run_experiment.py   # tests the decoder, writes results/
python make_dataset.py     # rebuilds data/synthetic/
python make_figures.py     # redraws the charts in the paper
cd .. && pytest            # runs the checks
```

To see the unit's screen, open `device/screen.html` in a browser. It is a simulation and reads no brain signal.

## Data

| Data | Source | In this repository |
|---|---|---|
| Synthetic EEG, 3 example users | Made by `src/make_dataset.py` | Yes, in [`data/synthetic`](data/README.md) |
| P300 recordings from 8 people with ALS | [BNCI 2014-008](https://neurotechx.github.io/moabb/generated/moabb.datasets.BNCI2014_008.html), Riccio et al. 2013 | No, downloaded by `src/run_real_data.py` |

```bash
pip install moabb
cd src && python run_real_data.py
```

The real-data script has been checked with MOABB's fake dataset only. **No result on real EEG has been produced yet.** If you run it, please open an issue with what you get.

## What is in here

| Folder | Contents |
|---|---|
| `paper/` | The 9-page paper, PDF and Word |
| `src/` | Decoder, synthetic EEG, experiment and figure code |
| `data/` | Synthetic dataset and its description |
| `results/` | The numbers behind the tables and charts |
| `hardware/` | 3D model: STL parts and CAD source |
| `device/` | Simulation of the unit's screen |
| `tests/` | Automatic checks, including the flash-rate limit |

## Safety

These faults are in the current 3D model and must be designed out before anyone wears it:

1. **Burns:** two bare charging contacts near the neck stay connected to the battery.
2. **Current through the skin:** no current limit is specified for the sensor leads.
3. **Battery damage:** a sensor wire enters 0.4 mm from the battery.
4. **Pressure sores:** the hard rear sensors press on the head if the wearer lies back.
5. **Seizures:** the two-per-second limit exists in software only. Screen every user, and never raise it.

It must never be a person's only way to call for help. Any test on people needs a qualified medical-device engineer and ethics approval.

## Licence

Code: [MIT](LICENSE). Paper, images, video, 3D model and synthetic data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To cite this work, use [`CITATION.cff`](CITATION.cff).
