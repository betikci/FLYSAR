import numpy as np
import pytest

from flysar.flyhash import HEADS, FlyHash, FlyHashClassifier


def blobs(n_per=60, d=32, n_cls=4, sep=3.0, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, sep, (n_cls, d))
    X = np.vstack([c + rng.normal(0, 1, (n_per, d)) for c in centers])
    y = np.repeat(np.arange(n_cls), n_per)
    return X, y


def test_projection_has_n_inputs_per_kc():
    enc = FlyHash(n_kc=500, n_inputs=7, random_state=0).fit(np.zeros((3, 40)))
    assert enc.W_.shape == (40, 500)
    assert (enc.W_.sum(axis=0) == 7).all()
    assert set(np.unique(enc.W_)) <= {0.0, 1.0}


@pytest.mark.parametrize("wta", [0.02, 0.05, 0.1])
def test_exactly_k_active(wta):
    X, _ = blobs()
    enc = FlyHash(n_kc=1000, wta_frac=wta, random_state=0)
    H = enc.fit_transform(X)
    assert H.dtype == bool
    assert (H.sum(axis=1) == enc.k_active).all()


def test_deterministic_with_seed():
    X, _ = blobs()
    a = FlyHash(random_state=3).fit_transform(X)
    b = FlyHash(random_state=3).fit_transform(X)
    c = FlyHash(random_state=4).fit_transform(X)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_locality_similar_inputs_share_more_kcs():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1, 64))
    near = x + rng.normal(0, 0.1, x.shape)
    far = rng.normal(size=(1, 64))
    enc = FlyHash(n_kc=2000, random_state=0).fit(x)
    hx, hn, hf = enc.transform(x), enc.transform(near), enc.transform(far)
    assert (hx & hn).sum() > (hx & hf).sum()


@pytest.mark.parametrize("head", HEADS)
def test_heads_learn_separable_blobs(head):
    X, y = blobs()
    clf = FlyHashClassifier(head=head, n_kc=1000, n_inputs=8, random_state=0).fit(X[::2], y[::2])
    acc = (clf.predict(X[1::2]) == y[1::2]).mean()
    assert acc > 0.9
    P = clf.predict_proba(X[1::2])
    assert np.allclose(P.sum(axis=1), 1)
    assert clf.model_nbytes() > 0


def test_string_labels_round_trip():
    X, y = blobs(n_cls=3)
    names = np.array(["a", "b", "c"])[y]
    clf = FlyHashClassifier(head="prototype", random_state=0).fit(X, names)
    assert set(clf.predict(X)) <= {"a", "b", "c"}
