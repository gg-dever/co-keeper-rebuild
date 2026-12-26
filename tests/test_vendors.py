import numpy as np

from cokeeper.vendors import VendorHistory


def history():
    keys = np.array(["tarnova cafe", "tarnova cafe", "pellwick fuel", ""], dtype=object)
    return VendorHistory().fit(keys, np.array([0, 0, 1, 2]), 3)


def test_exact_fuzzy_and_no_match():
    h = history()
    rows, similarity = h.match(np.array(["tarnova cafe", "tarnova caf", "zzz", ""], dtype=object))
    assert rows[0] == rows[1] >= 0
    assert similarity[0] == 1 and h.min_similarity <= similarity[1] < 1
    assert list(rows[2:]) == [-1, -1]


def test_account_mix_is_a_distribution_and_falls_back_to_the_prior():
    h = history()
    mix, _, support = h.account_mix(np.array(["tarnova cafe", "zzz"], dtype=object))
    np.testing.assert_allclose(mix.sum(axis=1), 1)
    assert mix[0].argmax() == 0 and support[0] == 2
    np.testing.assert_allclose(mix[1], h.prior_)
