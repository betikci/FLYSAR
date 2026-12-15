"""Split checks for the one-shot Phase 4B final run. No model is scored here."""

import sys

import numpy as np
import pytest

from flysar import data, splits

sys.path.insert(0, str(data.PROJECT_ROOT / "scripts"))
from final_phase4b import final_split  # noqa: E402


@pytest.fixture(scope="module")
def ds():
    return data.load()


def test_drift_final_trains_on_batches_1_2_and_tests_7_to_10(ds):
    train, groups = final_split(ds, "drift", 0)
    assert set(ds.batch[train]) == {1, 2}
    assert list(groups) == ["b7", "b8", "b9", "b10"]
    for name, rows in groups.items():
        assert set(ds.batch[rows]) == {int(name[1:])}


def test_weak_final_never_trains_on_weak_rows(ds):
    low = splits.low_conc_mask(ds)
    train, groups = final_split(ds, "weak", 0)
    assert not low[train].any()
    assert np.array_equal(groups["weak"], np.flatnonzero(low))
