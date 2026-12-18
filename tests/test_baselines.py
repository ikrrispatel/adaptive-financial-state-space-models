import numpy as np

from asm.baselines import ar1, exponential_smoothing, historical_mean, last_value, moving_average


def test_baselines_return_finite_horizon_forecasts() -> None:
    history = np.linspace(0, 1, 30) + np.sin(np.arange(30)) * 0.02
    forecasts = [
        last_value(history, 3),
        historical_mean(history, 3),
        moving_average(history, 5, 3),
        exponential_smoothing(history, 0.2, 3),
        ar1(history, 3),
    ]
    assert all(forecast.mean.shape == (3,) for forecast in forecasts)
    assert all(np.all(np.isfinite(forecast.mean)) for forecast in forecasts)
    assert all(np.all(forecast.variance > 0) for forecast in forecasts)
