import numpy as np
import pytest

from flysar import data, splits


@pytest.fixture(scope="module")
def ds():
    return data.load()


def test_dataset_shape(ds):
    assert ds.X.shape == (13910, 128)
    assert set(np.unique(ds.y)) == set(range(6))
    assert set(np.unique(ds.batch)) == set(range(1, 11))
    assert (ds.conc > 0).all()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_within_period_disjoint_and_early_only(ds, seed):
    s = splits.within_period(ds, seed)
    assert not set(s.train) & set(s.val)
    assert not set(s.train) & set(s.test)
    assert not set(s.val) & set(s.test)
    all_idx = np.concatenate([s.train, s.val, s.test])
    assert set(ds.batch[all_idx]) <= set(splits.EARLY_BATCHES)


def test_within_period_reproducible(ds):
    a, b = splits.within_period(ds, 7), splits.within_period(ds, 7)
    assert np.array_equal(a.train, b.train) and np.array_equal(a.test, b.test)


def test_drift_never_trains_on_later_batches(ds):
    s = splits.drift(ds, 0)
    assert set(ds.batch[s.train]) <= set(splits.EARLY_BATCHES)
    assert set(ds.batch[s.test]).isdisjoint(splits.EARLY_BATCHES)
    assert sorted(s.test_by_batch) == list(range(3, 11))
    for b, ix in s.test_by_batch.items():
        assert (ds.batch[ix] == b).all()


@pytest.mark.parametrize("k", [5, 10, 25])
def test_few_shot_k_per_class(ds, k):
    s = splits.few_shot(ds, k, seed=0)
    _, counts = np.unique(ds.y[s.train], return_counts=True)
    assert (counts == k).all()
    base = splits.within_period(ds, 0)
    assert set(s.train) <= set(base.train)


def test_scaler_fitted_on_train_only(ds):
    s = splits.within_period(ds, 0)
    sc = splits.fit_scaler(ds, s.train)
    Z = sc.transform(ds.X[s.train])
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-8)
