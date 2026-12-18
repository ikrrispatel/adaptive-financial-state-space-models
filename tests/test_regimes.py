import numpy as np

from asm.regimes import GaussianRegimeFilter


def test_regime_filter_detects_causal_shift() -> None:
    rng = np.random.default_rng(11)
    observations = np.concatenate([rng.normal(-2.0, 0.2, 80), rng.normal(2.0, 0.2, 80)])
    filter_ = GaussianRegimeFilter(
        means=np.array([-2.0, 2.0]),
        variances=np.array([0.04, 0.04]),
        transition=np.array([[0.98, 0.02], [0.02, 0.98]]),
    )
    probabilities, _ = filter_.filter(observations)
    detected = np.flatnonzero(probabilities[80:, 1] > 0.8)
    assert detected.size > 0
    assert detected[0] < 15


def test_missing_regime_observation_preserves_probabilities() -> None:
    filter_ = GaussianRegimeFilter.fit(np.arange(20, dtype=float))
    before = filter_.update(0.0).probabilities
    after = filter_.update(float("nan")).probabilities
    assert np.allclose(before, after)


def test_regime_fit_is_prefix_scoped() -> None:
    prefix = np.concatenate([np.zeros(40), np.ones(10)])
    extended = np.concatenate([prefix, np.full(40, 100.0)])
    first = GaussianRegimeFilter.fit(prefix)
    second = GaussianRegimeFilter.fit(extended[:50])
    assert np.allclose(first.means, second.means)
    assert np.allclose(first.variances, second.variances)
