import numpy as np
import pytest

from flysar import data, splits
from flysar.evaluate import macro_f1, select, val_score
from flysar.lsh import SignLSH
from flysar.models import MAIN_MODEL, MODELS


@pytest.fixture(scope="module")
def ds():
    return data.load()


def test_lsh_bits_and_seed():
    X = np.random.default_rng(0).normal(size=(50, 20))
    a = SignLSH(300, 1).fit_transform(X)
    assert a.shape == (50, 300) and set(np.unique(a)) == {0.0, 1.0}
    assert np.array_equal(a, SignLSH(300, 1).fit_transform(X))
    assert not np.array_equal(a, SignLSH(300, 2).fit_transform(X))


def test_lsh_hamming_tracks_angle():
    # P(bit differs) = angle / pi for sign random projections
    X = np.array([[1.0, 0.0], [0.0, 1.0]])
    H = SignLSH(20000, 0).fit_transform(X)
    assert abs((H[0] != H[1]).mean() - 0.5) < 0.02


@pytest.mark.parametrize("name", MODELS)
def test_every_model_fits_and_beats_chance(ds, name):
    s = splits.few_shot(ds, 10, 0)
    assert val_score(ds, s, name, MODELS[name].configs()[0], 0) > 0.3


def test_tuning_never_reads_test_rows(ds):
    s = splits.within_period(ds, 0)
    X = ds.X.copy()
    X[s.test] = np.nan
    poisoned = data.GasDataset(X, ds.y, ds.conc, ds.batch)
    p = MODELS[MAIN_MODEL].configs()[0]
    assert val_score(poisoned, s, MAIN_MODEL, p, 0) == val_score(ds, s, MAIN_MODEL, p, 0)


def test_macro_f1_ignores_absent_gases():
    assert macro_f1(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])) == 1.0
    # predicting an absent gas costs recall but adds no zero-F1 class
    assert macro_f1(np.array([0, 0, 1, 1]), np.array([0, 5, 1, 1])) == pytest.approx((2 / 3 + 1) / 2)


def test_select_breaks_ties_towards_first():
    assert select([{"a": 1}, {"a": 2}, {"a": 3}], [0.5, 0.9, 0.9]) == ({"a": 2}, 0.9)
