"""Tests for Gamma distribution functions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy import stats as jax_stats
from scipy import special, stats
from tensorflow_probability.substrates.jax import distributions as tfd

from mmmjax import (
    exponential_logpdf,
    gamma,
    gamma_logcdf,
    gamma_logpdf,
    gamma_logsf,
    gamma_rng,
)


def test_gamma_logpdf_matches_known_values() -> None:
    values = jnp.array([0.25, 1.0, 3.0], dtype=jnp.float32)
    expected = jnp.array(
        [-1.4625537844973295, -0.6581122428174937, -2.410193809815329],
        dtype=jnp.float32,
    )

    result = gamma_logpdf(values, 2.5, 1.7)

    assert jnp.allclose(result, expected)


def test_gamma_logpdf_matches_scipy_reference_grid() -> None:
    values = np.array([1e-30, 0.01, 0.1, 0.75, 1.0, 4.0, 20.0, 1e20], dtype=np.float32)
    shapes = np.array([0.1, 0.5, 1.0, 2.5, 7.999, 8.0, 50.0, 3.0], dtype=np.float32)
    rates = np.array([1e-10, 0.1, 1.0, 1.7, 8.0, 25.0, 0.001, 1e-10], dtype=np.float32)
    expected = stats.gamma.logpdf(
        values.astype(np.float64),
        a=shapes.astype(np.float64),
        scale=1 / rates.astype(np.float64),
    )

    result = gamma_logpdf(values, shapes, rates)

    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)


@pytest.mark.slow
def test_gamma_logpdf_gradients_match_analytic_reference_grid() -> None:
    values = np.array([1e-4, 0.2, 1.0, 3.0, 100.0], dtype=np.float32)
    shapes = np.array([0.2, 1.0, 2.5, 8.0, 50.0], dtype=np.float32)
    rates = np.array([1e-3, 0.7, 2.0, 8.0, 1.0], dtype=np.float32)
    expected = np.stack(
        [
            (shapes - 1) / values - rates,
            np.log(rates) + np.log(values) - special.digamma(shapes),
            shapes / rates - values,
        ],
        axis=-1,
    )

    gradients = jax.vmap(jax.grad(gamma_logpdf, argnums=(0, 1, 2)))(values, shapes, rates)
    result = np.stack(gradients, axis=-1)

    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)


def test_gamma_returns_scalar_sum() -> None:
    values = jnp.array([0.25, 1.0, 3.0])

    result = gamma(values, 2.5, 1.7)

    assert result.shape == ()
    assert jnp.allclose(result, -4.530859837130152)


def test_gamma_logpdf_broadcasts_arguments() -> None:
    values = jnp.array([[0.25], [2.0]])
    shapes = jnp.array([0.5, 1.0, 3.0])
    rates = jnp.array([0.5, 1.0, 2.0])
    expected = jnp.array(
        [
            [-0.3507913526447274, -0.25, -1.8862943611198904],
            [-2.2655121234846454, -2.0, -1.2274112777602189],
        ]
    )

    result = gamma_logpdf(values, shapes, rates)

    assert result.shape == (2, 3)
    assert jnp.allclose(result, expected)
    assert jnp.allclose(gamma(values, shapes, rates), jnp.sum(expected))


@pytest.mark.parametrize(
    ("function", "reference"),
    [
        pytest.param(gamma_logcdf, stats.gamma.logcdf, id="logcdf"),
        pytest.param(gamma_logsf, stats.gamma.logsf, id="logsf"),
    ],
)
def test_gamma_log_probabilities_match_scipy(function, reference) -> None:
    values = np.array([0.1, 1.0, 5.0], dtype=np.float32)
    shapes = np.array([0.5, 2.5, 8.0], dtype=np.float32)
    rates = np.array([0.8, 1.7, 3.0], dtype=np.float32)
    expected = reference(
        values.astype(np.float64),
        a=shapes.astype(np.float64),
        scale=1 / rates.astype(np.float64),
    )

    result = function(values, shapes, rates)

    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)


@pytest.mark.slow
def test_gamma_log_probabilities_broadcast_arguments() -> None:
    values = jnp.array([[0.25], [2.0]])
    shapes = jnp.array([0.5, 1.0, 3.0])
    rates = jnp.array([0.5, 1.0, 2.0])

    log_cdf = gamma_logcdf(values, shapes, rates)
    log_survival = gamma_logsf(values, shapes, rates)

    assert log_cdf.shape == (2, 3)
    assert log_survival.shape == (2, 3)
    assert jnp.allclose(jnp.logaddexp(log_cdf, log_survival), 0, atol=2e-6)


@pytest.mark.slow
def test_gamma_log_probabilities_enforce_support_and_endpoints() -> None:
    values = jnp.array([-jnp.inf, -1.0, -0.0, 0.0, jnp.inf, jnp.nan])

    log_cdf = gamma_logcdf(values, 2.5, 1.7)
    log_survival = gamma_logsf(values, 2.5, 1.7)

    assert jnp.all(jnp.isneginf(log_cdf[:4]))
    assert log_cdf[4] == 0
    assert jnp.isnan(log_cdf[5])
    assert jnp.all(log_survival[:4] == 0)
    assert jnp.isneginf(log_survival[4])
    assert jnp.isnan(log_survival[5])


@pytest.mark.slow
@pytest.mark.parametrize("function", [gamma_logcdf, gamma_logsf])
def test_gamma_log_probabilities_reject_invalid_parameters(function) -> None:
    invalid = jnp.array([0.0, -1.0, jnp.inf, jnp.nan])

    invalid_shapes = function(-1.0, invalid, 1.0)
    invalid_rates = function(-1.0, 1.0, invalid)

    assert jnp.all(jnp.isnan(invalid_shapes))
    assert jnp.all(jnp.isnan(invalid_rates))


@pytest.mark.slow
@pytest.mark.parametrize("function", [gamma_logcdf, gamma_logsf])
def test_gamma_log_probability_gradients_match_public_jax(function) -> None:
    arguments = (jnp.float32(1.25), jnp.float32(2.5), jnp.float32(1.7))
    jax_function = jax_stats.gamma.logcdf if function is gamma_logcdf else jax_stats.gamma.logsf

    def reference(value, shape, rate):
        return jax_function(rate * value, shape)

    result = jax.grad(function, argnums=(0, 1, 2))(*arguments)
    expected = jax.grad(reference, argnums=(0, 1, 2))(*arguments)

    for gradient, expected_gradient in zip(result, expected, strict=True):
        assert jnp.allclose(gradient, expected_gradient, rtol=2e-6, atol=2e-6)


def test_gamma_logcdf_remains_finite_below_float32_probability_range() -> None:
    values = np.array([1e-4, 5e-5, 1e-5], dtype=np.float32)
    shapes = np.array([8.0, 8.0, 20.0], dtype=np.float32)
    rates = np.ones(3, dtype=np.float32)
    expected = stats.gamma.logcdf(
        values.astype(np.float64),
        a=shapes.astype(np.float64),
    )

    result = gamma_logcdf(values, shapes, rates)
    compiled_result = jax.jit(gamma_logcdf)(values, shapes, rates)

    assert jnp.all(jnp.isfinite(result))
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-5)
    np.testing.assert_allclose(compiled_result, expected, rtol=3e-6, atol=3e-5)


@pytest.mark.slow
def test_gamma_logcdf_deep_tail_gradients_match_scipy() -> None:
    value = np.float32(1e-5)
    shape = np.float32(20.0)
    rate = np.float32(1.0)
    expected_log_probability = stats.gamma.logcdf(value, a=shape)
    expected_value = np.exp(stats.gamma.logpdf(value, a=shape) - expected_log_probability)
    shape_reference = float(shape)
    shape_step = 1e-3
    expected_shape = (
        stats.gamma.logcdf(value, a=shape_reference + shape_step)
        - stats.gamma.logcdf(value, a=shape_reference - shape_step)
    ) / (2 * shape_step)
    expected_rate = value * expected_value

    result = jax.grad(gamma_logcdf, argnums=(0, 1, 2))(value, shape, rate)
    compiled_result = jax.jit(jax.grad(gamma_logcdf, argnums=(0, 1, 2)))(
        value,
        shape,
        rate,
    )

    for gradients in (result, compiled_result):
        assert jnp.allclose(gradients[0], expected_value, rtol=1e-5, atol=0)
        assert jnp.allclose(gradients[1], expected_shape, rtol=2e-5, atol=2e-6)
        assert jnp.allclose(gradients[2], expected_rate, rtol=1e-5, atol=0)


@pytest.mark.slow
def test_gamma_logsf_remains_finite_below_float32_probability_range() -> None:
    values = np.array([96.0, 108.0, 112.0, 128.0, 256.0], dtype=np.float32)
    shapes = np.array([8.0, 8.0, 8.0, 8.0, 32.0], dtype=np.float32)
    rates = np.ones(5, dtype=np.float32)
    expected = stats.gamma.logsf(
        values.astype(np.float64),
        a=shapes.astype(np.float64),
    )

    result = gamma_logsf(values, shapes, rates)
    compiled_result = jax.jit(gamma_logsf)(values, shapes, rates)

    assert jnp.all(jnp.isfinite(result))
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-5)
    np.testing.assert_allclose(compiled_result, expected, rtol=3e-6, atol=3e-5)


@pytest.mark.slow
def test_gamma_logsf_deep_tail_gradients_match_scipy() -> None:
    value = np.float32(256.0)
    shape = np.float32(32.0)
    rate = np.float32(1.0)
    expected_log_probability = stats.gamma.logsf(value, a=shape)
    expected_value = -np.exp(stats.gamma.logpdf(value, a=shape) - expected_log_probability)
    shape_reference = float(shape)
    shape_step = 1e-3
    expected_shape = (
        stats.gamma.logsf(value, a=shape_reference + shape_step)
        - stats.gamma.logsf(value, a=shape_reference - shape_step)
    ) / (2 * shape_step)
    expected_rate = value * expected_value

    result = jax.grad(gamma_logsf, argnums=(0, 1, 2))(value, shape, rate)
    compiled_result = jax.jit(jax.grad(gamma_logsf, argnums=(0, 1, 2)))(
        value,
        shape,
        rate,
    )

    for gradients in (result, compiled_result):
        assert jnp.allclose(gradients[0], expected_value, rtol=1e-5, atol=0)
        assert jnp.allclose(gradients[1], expected_shape, rtol=2e-5, atol=2e-6)
        assert jnp.allclose(gradients[2], expected_rate, rtol=1e-5, atol=0)


@pytest.mark.slow
@pytest.mark.skipif(not jax.enable_x64.value, reason="JAX 64-bit mode is disabled")
@pytest.mark.parametrize(
    ("function", "value", "shape", "expected", "expected_gradients"),
    [
        (
            gamma_logcdf,
            1e-50,
            8.0,
            -931.6386401003635,
            (8e50, -117.2698961276579, 8.0),
        ),
        (
            gamma_logsf,
            1000.0,
            8.0,
            -960.1638568779119,
            (-0.99300703509078, 4.893119824041108, -993.00703509078),
        ),
    ],
)
def test_gamma_log_probabilities_match_deep_float64_references(
    function,
    value: float,
    shape: float,
    expected: float,
    expected_gradients: tuple[float, float, float],
) -> None:
    arguments = (jnp.float64(value), jnp.float64(shape), jnp.float64(1.0))

    result = function(*arguments)
    gradients = jax.grad(function, argnums=(0, 1, 2))(*arguments)
    compiled_result, compiled_gradients = jax.jit(jax.value_and_grad(function, argnums=(0, 1, 2)))(*arguments)

    assert jnp.allclose(result, expected, rtol=2e-12, atol=2e-12)
    assert jnp.allclose(compiled_result, expected, rtol=2e-12, atol=2e-12)
    for current_gradients in (gradients, compiled_gradients):
        for gradient, expected_gradient in zip(
            current_gradients,
            expected_gradients,
            strict=True,
        ):
            assert jnp.allclose(gradient, expected_gradient, rtol=5e-11, atol=0)


@pytest.mark.slow
def test_gamma_homogeneous_ordinary_batch_matches_independent_references() -> None:
    values = jnp.linspace(0.05, 2.0, 12, dtype=jnp.float32).reshape(4, 3)
    shapes = jnp.array([0.2, 2.5, 7.5], dtype=jnp.float32)
    rates = jnp.array([0.3, 1.7, 5.0], dtype=jnp.float32)
    value_tangents = jnp.linspace(-0.2, 0.2, 12, dtype=jnp.float32).reshape(4, 3)
    shape_tangents = jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32)
    rate_tangents = jnp.array([-0.3, 0.2, 0.1], dtype=jnp.float32)

    values_reference = np.asarray(values, dtype=np.float64)
    shapes_reference = np.asarray(shapes, dtype=np.float64)
    rates_reference = np.asarray(rates, dtype=np.float64)
    expected_logpdf = stats.gamma.logpdf(
        values_reference,
        a=shapes_reference,
        scale=1 / rates_reference,
    )
    value_derivatives = (shapes_reference - 1) / values_reference - rates_reference
    shape_derivatives = np.log(rates_reference) + np.log(values_reference) - special.digamma(shapes_reference)
    rate_derivatives = shapes_reference / rates_reference - values_reference
    expected_parameter_gradients = (
        np.sum(shape_derivatives, axis=0),
        np.sum(rate_derivatives, axis=0),
    )
    expected_tangent = (
        value_derivatives * np.asarray(value_tangents)
        + shape_derivatives * np.asarray(shape_tangents)
        + rate_derivatives * np.asarray(rate_tangents)
    )

    result = jax.jit(gamma_logpdf)(values, shapes, rates)
    density, parameter_gradients = jax.jit(jax.value_and_grad(gamma, argnums=(1, 2)))(values, shapes, rates)
    _, tangent = jax.jvp(
        gamma_logpdf,
        (values, shapes, rates),
        (value_tangents, shape_tangents, rate_tangents),
    )

    np.testing.assert_allclose(result, expected_logpdf, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(density, np.sum(expected_logpdf), rtol=3e-6, atol=3e-6)
    for gradient, expected_gradient in zip(parameter_gradients, expected_parameter_gradients, strict=True):
        np.testing.assert_allclose(gradient, expected_gradient, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(tangent, expected_tangent, rtol=3e-6, atol=3e-6)


def test_gamma_logpdf_handles_cancellation_at_ordinary_shapes() -> None:
    values = np.array([0.23502053, 0.0030310706], dtype=np.float32)
    shapes = np.array([7.1753564, 7.868198], dtype=np.float32)
    rates = np.array([49.62212, 584.56934], dtype=np.float32)
    expected = stats.gamma.logpdf(
        values.astype(np.float64),
        a=shapes.astype(np.float64),
        scale=1 / rates.astype(np.float64),
    )

    result = gamma_logpdf(values, shapes, rates)
    compiled_result = jax.jit(gamma_logpdf)(values, shapes, rates)

    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(compiled_result, expected, rtol=3e-6, atol=3e-6)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("shape_value", "rate_value", "mode_direction"),
    [
        (0.2, 1e-20, 0.0),
        (7.5, 1e-30, np.inf),
    ],
)
def test_gamma_logpdf_preserves_gradients_near_extreme_modes(
    shape_value: float,
    rate_value: float,
    mode_direction: float,
) -> None:
    shape = np.float32(shape_value)
    rate = np.float32(rate_value)
    mode = np.float32(shape / rate)
    value = np.nextafter(mode, np.float32(mode_direction))
    expected = np.array(
        [
            (float(shape) - 1) / float(value) - float(rate),
            np.log(float(rate)) + np.log(float(value)) - special.digamma(float(shape)),
            float(shape) / float(rate) - float(value),
        ]
    )

    gradients = jax.grad(gamma_logpdf, argnums=(0, 1, 2))(value, shape, rate)
    compiled_gradients = jax.jit(jax.grad(gamma_logpdf, argnums=(0, 1, 2)))(value, shape, rate)

    for result in (np.asarray(gradients), np.asarray(compiled_gradients)):
        np.testing.assert_allclose(result[0], expected[0], rtol=3e-6, atol=0)
        np.testing.assert_allclose(result[1], expected[1], rtol=0, atol=5e-7)
        np.testing.assert_allclose(result[2], expected[2], rtol=0.1, atol=0)


def test_gamma_ordinary_shapes_handle_extreme_value_rate_pairs() -> None:
    smallest_normal = np.finfo(np.float32).tiny
    largest = np.finfo(np.float32).max
    values = np.array([smallest_normal, largest, smallest_normal, largest], dtype=np.float32)
    rates = np.array([largest, smallest_normal, smallest_normal, largest], dtype=np.float32)
    shape = np.float32(2.5)
    expected = stats.gamma.logpdf(
        values.astype(np.float64),
        a=np.float64(shape),
        scale=1 / rates.astype(np.float64),
    )

    result = gamma_logpdf(values, shape, rates)

    np.testing.assert_allclose(result[:3], expected[:3], rtol=3e-6, atol=3e-6)
    assert jnp.isneginf(result[3])


def test_gamma_logpdf_uses_zero_boundary_limits() -> None:
    values = jnp.array([[0.0], [-0.0]])
    shapes = jnp.array([0.5, 1.0, 2.0])
    rate = 1.7

    result = gamma_logpdf(values, shapes, rate)

    assert result.shape == (2, 3)
    assert jnp.all(jnp.isposinf(result[:, 0]))
    assert jnp.allclose(result[:, 1], jnp.log(rate))
    assert jnp.all(jnp.isneginf(result[:, 2]))


def test_gamma_logpdf_enforces_support_and_propagates_nan() -> None:
    values = jnp.array([-jnp.inf, -1.0, jnp.inf, jnp.nan])

    result = gamma_logpdf(values, 2.5, 1.7)

    assert jnp.all(jnp.isneginf(result[:3]))
    assert jnp.isnan(result[3])


def test_gamma_logpdf_rejects_invalid_parameters_before_support_check() -> None:
    invalid_parameters = jnp.array([0.0, -1.0, jnp.inf, jnp.nan])

    invalid_shapes = gamma_logpdf(-1.0, invalid_parameters, 1.0)
    invalid_rates = gamma_logpdf(-1.0, 1.0, invalid_parameters)

    assert jnp.all(jnp.isnan(invalid_shapes))
    assert jnp.all(jnp.isnan(invalid_rates))


def test_gamma_logpdf_handles_extreme_valid_parameters() -> None:
    rates = jnp.array([1e-30, jnp.finfo(jnp.float32).max], dtype=jnp.float32)
    tiny_shape = jnp.asarray(jnp.finfo(jnp.float32).tiny)

    rate_result = gamma_logpdf(jnp.zeros(2, dtype=jnp.float32), 1.0, rates)
    shape_result = gamma_logpdf(0.0, tiny_shape, 1.0)
    interior_result = gamma_logpdf(jnp.float32(1e-30), 2.0, jnp.float32(1e-30))

    assert jnp.all(jnp.isfinite(rate_result))
    assert jnp.allclose(rate_result, jnp.log(rates))
    assert jnp.isposinf(shape_result)
    assert jnp.isfinite(interior_result)
    assert jnp.allclose(interior_result, -207.2326583694641)


def test_gamma_logpdf_remains_accurate_for_concentrated_shape() -> None:
    value = jnp.float32(1.0)
    shape = jnp.float32(1e8)
    rate = jnp.float32(1e8)

    result = gamma_logpdf(value, shape, rate)
    gradients = jax.grad(gamma, argnums=(0, 1, 2))(value, shape, rate)

    assert jnp.allclose(result, 8.291401863098145, rtol=2e-7, atol=0)
    assert jnp.allclose(
        jnp.asarray(gradients),
        jnp.array([-1.0, 5.000000413701855e-9, 0.0]),
        rtol=2e-7,
        atol=0,
    )


@pytest.mark.slow
def test_gamma_logpdf_preserves_displacement_near_large_shape_mode() -> None:
    value = jnp.float32(1.000100016593933)
    shape = jnp.float32(1e8)
    rate = jnp.float32(1e8)

    result = gamma_logpdf(value, shape, rate)
    gradients = jax.grad(gamma_logpdf, argnums=(0, 1, 2))(value, shape, rate)

    assert jnp.allclose(result, 7.791169166564941, rtol=3e-7, atol=0)
    assert jnp.allclose(
        jnp.asarray(gradients),
        jnp.array([-10001.6591796875, 0.00010001659393310547, -0.00010001659393310547]),
        rtol=3e-6,
        atol=0,
    )


def test_gamma_logpdf_handles_maximum_finite_concentrated_shape() -> None:
    shape = jnp.asarray(jnp.finfo(jnp.float32).max)

    result = gamma_logpdf(jnp.float32(1.0), shape, shape)
    gradients = jax.grad(gamma_logpdf, argnums=(0, 1, 2))(jnp.float32(1.0), shape, shape)

    assert jnp.isfinite(result)
    assert jnp.allclose(result, 43.442481994628906, rtol=2e-7, atol=0)
    assert jnp.all(jnp.isfinite(jnp.asarray(gradients)))


@pytest.mark.skipif(not jax.enable_x64.value, reason="JAX 64-bit mode is disabled")
def test_gamma_logpdf_remains_accurate_at_extreme_float64_shape() -> None:
    shape = jnp.float64(1e20)

    result = gamma_logpdf(jnp.float64(1.0), shape, shape)

    assert jnp.allclose(result, 22.106912396735783, rtol=1e-14, atol=0)


def test_gamma_with_unit_shape_matches_exponential() -> None:
    values = jnp.array([0.0, 0.25, 1.5, jnp.inf])
    rate = 1.7

    result = gamma_logpdf(values, 1.0, rate)

    assert jnp.allclose(result, exponential_logpdf(values, rate))


@pytest.mark.slow
def test_gamma_is_differentiable_with_respect_to_value() -> None:
    values = jnp.array([0.25, 1.0, 3.0])
    shape = 2.5
    rate = 1.7
    expected = jnp.array([4.3, -0.2, -1.2])

    result = jax.grad(lambda current_values: gamma(current_values, shape, rate))(values)

    assert jnp.allclose(result, expected)


@pytest.mark.slow
def test_gamma_is_differentiable_with_respect_to_shape() -> None:
    values = jnp.array([0.25, 1.0, 3.0])

    result = jax.grad(lambda current_shape: gamma(values, current_shape, 1.7))(2.5)

    assert jnp.allclose(result, -0.8052672412009992)


@pytest.mark.slow
def test_gamma_is_differentiable_with_respect_to_rate() -> None:
    values = jnp.array([0.25, 1.0, 3.0])

    result = jax.grad(lambda current_rate: gamma(values, 2.5, current_rate))(1.7)

    assert jnp.allclose(result, 0.16176470588235325)


@pytest.mark.slow
def test_gamma_logpdf_supports_higher_order_differentiation() -> None:
    parameters = jnp.array([1.0, 2.5, 1.7], dtype=jnp.float32)
    expected = jnp.array(
        [
            [-1.5, 1.0, -1.0],
            [1.0, -0.49035776, 0.5882353],
            [-1.0, 0.5882353, -0.8650519],
        ]
    )

    result = jax.hessian(lambda arguments: gamma_logpdf(*arguments))(parameters)

    assert jnp.allclose(result, expected, rtol=2e-6, atol=1e-7)


def test_gamma_logpdf_supports_forward_mode_differentiation() -> None:
    primals = (jnp.float32(1.0), jnp.float32(2.5), jnp.float32(1.7))
    tangents = (jnp.float32(0.2), jnp.float32(-0.3), jnp.float32(0.4))

    _, result = jax.jvp(gamma_logpdf, primals, tangents)

    assert jnp.allclose(result, 0.19999381099)


@pytest.mark.parametrize(
    "arguments",
    [
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 0.0),
        (jnp.nan, 1.0, 1.0),
    ],
)
def test_gamma_logpdf_gradients_propagate_invalid_inputs(arguments) -> None:
    gradients = jax.grad(gamma_logpdf, argnums=(0, 1, 2))(*arguments)

    assert jnp.all(jnp.isnan(jnp.asarray(gradients)))


@pytest.mark.slow
def test_gamma_can_be_vectorized_over_datasets() -> None:
    values = jnp.array([[0.25, 1.0], [0.5, 2.0]])
    shapes = jnp.array([1.5, 3.0])
    rates = jnp.array([0.5, 2.0])

    result = jax.vmap(gamma)(values, shapes, rates)
    expected = jnp.stack([gamma(value, shape, rate) for value, shape, rate in zip(values, shapes, rates, strict=True)])

    assert jnp.allclose(result, expected)


@pytest.mark.slow
def test_gamma_rng_uses_distribution_sampler() -> None:
    key = jax.random.key(42)
    shapes = jnp.array([0.5, 2.5], dtype=jnp.float32)
    rates = jnp.array([1.7, 0.8], dtype=jnp.float32)
    expected = tfd.Gamma(shapes, rate=rates).sample((3,), seed=key)

    result = gamma_rng(key, shapes, rates, sample_shape=(3,))

    assert result.shape == (3, 2)
    assert jnp.array_equal(result, expected)
    assert jnp.all(result >= 0)


@pytest.mark.slow
def test_gamma_rng_uses_broadcast_parameter_shape() -> None:
    shapes = jnp.ones((2, 1))
    rates = jnp.ones(3)

    result = gamma_rng(jax.random.key(0), shapes, rates, sample_shape=(4,))

    assert result.shape == (4, 2, 3)


@pytest.mark.slow
def test_gamma_rng_matches_distribution_moments() -> None:
    samples = gamma_rng(jax.random.key(7), 4.0, 2.0, sample_shape=(50_000,))

    assert jnp.allclose(jnp.mean(samples), 2.0, rtol=0, atol=0.03)
    assert jnp.allclose(jnp.var(samples), 1.0, rtol=0, atol=0.06)


def test_gamma_rng_rejects_incompatible_parameter_shapes() -> None:
    with pytest.raises(
        ValueError,
        match=r"parameter shapes cannot be broadcast together: \(\(2,\), \(3,\)\)",
    ):
        gamma_rng(jax.random.key(0), jnp.ones(2), jnp.ones(3))
