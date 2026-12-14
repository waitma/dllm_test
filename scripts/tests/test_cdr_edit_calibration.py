"""Activate pllm; python -m pytest -q THIS_FILE."""
import numpy as np
import pytest

from downstream.cdr_edit_calibration import corrected, keep_multiplier


@pytest.mark.parametrize('noise', [.1, .5, .9])
def test_known_fixed_noise_weighted_posterior_is_recovered(noise):
    posterior = np.array([[.1, .6, .3], [.7, .2, .1]])
    draft = np.array([1, 2]);weights = np.full_like(posterior, 1/(noise+.05))
    weights[np.arange(2), draft] = .1/(1-noise+.05)
    weighted = posterior*weights;weighted /= weighted.sum(-1, keepdims=True)
    np.testing.assert_allclose(corrected(weighted, draft, keep_multiplier(noise)), posterior)


def test_only_the_observed_class_odds_change():
    probabilities = np.array([[.1, .4, .5]])
    actual = corrected(probabilities, [0], 10.)
    assert actual.argmax(-1).tolist() == [0]
    assert actual[0, 1]/actual[0, 2] == pytest.approx(.4/.5)
    with pytest.raises(ValueError):corrected(probabilities, [0], -1.)
