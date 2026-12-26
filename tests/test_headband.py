import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from headband import WORDS
from headband.decoder import Decoder, choose
from headband.schedule import highlight_order
from headband.synth import make_session


def test_never_faster_than_two_highlights_per_second():
    onset, _ = highlight_order(10, np.random.default_rng(1))
    assert np.diff(onset).min() >= 0.5
    with pytest.raises(ValueError):
        highlight_order(1, np.random.default_rng(1), soa=0.1)


def test_each_pass_shows_every_word_once_and_never_repeats():
    _, w = highlight_order(50, np.random.default_rng(2))
    assert all(sorted(p) == list(range(len(WORDS))) for p in w.reshape(50, -1))
    assert (np.diff(w) != 0).all()


def test_stays_silent_without_evidence():
    assert choose(np.zeros((10, 6)))[0] is None


def test_finds_a_very_clear_response_and_not_a_missing_one():
    def accuracy(uv):
        d = Decoder().fit(make_session(12, uv, 7, session=1))
        t = make_session(12, uv, 7, session=2)
        return (d.evidence(t)[:, -1].argmax(axis=1) == t["target"]).mean()
    assert accuracy(20) > 0.9
    assert accuracy(0) < 0.6
