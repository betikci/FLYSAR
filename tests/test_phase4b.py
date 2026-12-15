import numpy as np
import pytest

from flysar import data, splits
from flysar.flyhash import FlyHash, FlyHashClassifier
from flysar.preprocess import PREPS, make_prep, sensor_pattern, signed_log
from sklearn.pipeline import make_pipeline

X = np.random.default_rng(0).normal(size=(40, 128))


@pytest.fixture(scope="module")
def ds():
    return data.load()


def test_signed_wiring():
    W = FlyHash(n_kc=300, n_inputs=6, wiring="signed", random_state=0).fit(X).W_
    assert (np.abs(W).sum(0) == 6).all() and (W < 0).any() and (W > 0).any()


def test_sensor_wiring_uses_one_feature_type_from_distinct_sensors():
    W = FlyHash(n_kc=300, n_inputs=6, wiring="sensor", random_state=0).fit(X).W_
    for j in range(300):
        idx = np.flatnonzero(W[:, j])
        assert len(idx) == 6 and len(set(idx % 8)) == 1 and len(set(idx // 8)) == 6


def test_graded_outputs_share_winners_with_binary():
    kw = dict(n_kc=500, wta_frac=0.1, wiring="signed", random_state=0)
    b = FlyHash(**kw).fit_transform(X)
    for out in ("value", "excess"):
        g = FlyHash(**kw, output=out).fit_transform(X)
        assert np.array_equal(g != 0, b)
        assert np.abs(g).sum() / b.sum() == pytest.approx(1, abs=1e-3)
    assert (g >= 0).all()


def test_graded_output_rejected_for_knn():
    with pytest.raises(ValueError):
        FlyHashClassifier(head="knn", output="value").fit(X, np.arange(40) % 2)


def test_pattern_removes_common_gain():
    P = np.abs(X) * 1000 + 1000           # large responses: log(1+x) ~ log(x)
    assert np.allclose(sensor_pattern(P), sensor_pattern(3 * P), atol=2e-3)
    assert not np.allclose(signed_log(P), signed_log(3 * P), atol=0.1)


@pytest.mark.parametrize("prep", PREPS)
def test_preps_finite(ds, prep):
    assert np.isfinite(make_pipeline(*make_prep(prep)).fit_transform(ds.X)).all()


def test_pseudo_low_never_touches_final_weak_rows(ds):
    low = splits.low_conc_mask(ds)
    s = splits.pseudo_low_conc(ds, 0)
    assert not low[s.train].any() and not low[s.val].any()
    assert not set(s.train) & set(s.val) and set(ds.y[s.val]) == set(range(6))
