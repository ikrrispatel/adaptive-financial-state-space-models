import pytest

from asm.neural import NeuralStateSpace, count_parameters, gaussian_nll, set_seed, train_model

torch = pytest.importorskip("torch")


def test_neural_state_space_shapes_and_positive_variance() -> None:
    set_seed(4)
    model = NeuralStateSpace(input_dim=2, state_dim=5, hidden_dim=10)
    inputs = torch.randn(3, 7, 2)
    forecast = model(inputs)
    assert forecast.means.shape == inputs.shape
    assert forecast.variances.shape == inputs.shape
    assert forecast.final_state.shape == (3, 5)
    assert torch.all(forecast.variances > 0)
    assert count_parameters(model) > 0
    assert torch.isfinite(gaussian_nll(forecast, inputs))


def test_forecast_at_t_does_not_consume_current_target() -> None:
    set_seed(5)
    model = NeuralStateSpace(input_dim=1, state_dim=3, hidden_dim=6)
    inputs = torch.randn(2, 6, 1)
    changed = inputs.clone()
    changed[:, 3] += 100.0
    original = model(inputs).means
    altered = model(changed).means
    assert torch.allclose(original[:, 3], altered[:, 3])
    assert not torch.allclose(original[:, 4], altered[:, 4])


def test_cpu_training_is_reproducible_and_improves_loss() -> None:
    inputs = torch.zeros(4, 8, 1)
    targets = torch.ones(4, 8, 1) * 0.25
    set_seed(10)
    model_a, history_a = train_model(
        NeuralStateSpace(1, 3, 6), inputs, targets, epochs=10, device=torch.device("cpu")
    )
    set_seed(10)
    model_b, history_b = train_model(
        NeuralStateSpace(1, 3, 6), inputs, targets, epochs=10, device=torch.device("cpu")
    )
    assert history_a[-1] < history_a[0]
    assert history_a == pytest.approx(history_b, rel=1e-6, abs=1e-6)
    for first, second in zip(model_a.parameters(), model_b.parameters(), strict=True):
        assert torch.allclose(first, second, atol=1e-6)
