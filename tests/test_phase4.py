import numpy as np
import pytest

from flysar import data, splits
from flysar.evaluate import cv_score, usable_configs
from flysar.models import MAIN_MODEL, MODELS


@pytest.fixture(scope="module")
def ds():
    return data.load()


def test_unseen_low_trains_only_on_stronger_samples(ds):
    s = splits.unseen_low_conc(ds, 0)
    seen = np.concatenate([s.train, s.val])
    assert not set(seen) & set(s.test)
    assert set(ds.batch[np.concatenate([seen, s.test])]) == set(splits.EARLY_BATCHES)
    for g in range(6):
        assert ds.conc[s.test][ds.y[s.test] == g].max() < ds.conc[seen][ds.y[seen] == g].min()


def test_few_shot_tuning_reads_only_its_samples(ds):
    s = splits.few_shot(ds, 5, 0)
    X = np.full_like(ds.X, np.nan)
    X[s.train] = ds.X[s.train]
    only = data.GasDataset(X, ds.y, ds.conc, ds.batch)
    p = MODELS[MAIN_MODEL].configs()[0]
    assert cv_score(only, s.train, MAIN_MODEL, p, 0) == cv_score(ds, s.train, MAIN_MODEL, p, 0)


def test_pca_configs_limited_by_sample_count():
    assert max(c["n"] for c in usable_configs("pca_knn", 24)) == 20
    assert len(usable_configs("svm_rbf", 24)) == len(MODELS["svm_rbf"].configs())
