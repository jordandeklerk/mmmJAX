"""Tests for Bernoulli distribution functions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.stats import bernoulli as jax_bernoulli_distribution
from scipy import special, stats

from mmmjax import (
    bernoulli,
    bernoulli_logcdf,
    bernoulli_logit,
    bernoulli_logit_logcdf,
    bernoulli_logit_logpmf,
    bernoulli_logit_logsf,
    bernoulli_logit_rng,
    bernoulli_logpmf,
    bernoulli_logsf,
    bernoulli_rng,
)


def test_bernoulli_logpmf_matches_scipy_across_support_and_broadcasting() -> None:
    values = np.array([[-1.0], [0.0], [1.0], [2.0], [0.5], [np.nan]], dtype=np.float32)
    probabilities = np.array([0.0, 0.2, 0.8, 1.0], dtype=np.float32)
    expected = stats.bernoulli.logpmf(values.astype(np.float64), probabilities.astype(np.float64))

    result = bernoulli_logpmf(values, probabilities)

    assert result.shape == (6, 4)
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=0, equal_nan=True)


@pytest.mark.slow
def test_bernoulli_logpmf_matches_jax_on_binary_support() -> None:
    values = jnp.array([[0], [1]])
    probabilities = jnp.array([0.0, 0.2, 0.8, 1.0])
    expected = jax_bernoulli_distribution.logpmf(values, probabilities)

    result = bernoulli_logpmf(values, probabilities)
    compiled = jax.jit(bernoulli_logpmf)(values, probabilities)

    assert jnp.allclose(result, expected)
    assert jnp.array_equal(compiled, result)


@pytest.mark.parametrize(
    ("value", "probability", "expected"),
    [
        (0, 0.0, 0.0),
        (1, 0.0, -jnp.inf),
        (0, 1.0, -jnp.inf),
        (1, 1.0, 0.0),
        (False, 0.2, -0.22314355131420976),
        (True, 0.2, -1.6094379124341003),
    ],
)
def test_bernoulli_logpmf_matches_known_values(value, probability: float, expected: float) -> None:
    result = bernoulli_logpmf(value, probability)

    assert jnp.allclose(result, expected)


def test_bernoulli_logpmf_requires_exact_binary_values() -> None:
    values = jnp.array(
        [
            -jnp.inf,
            -1.0,
            -jnp.finfo(jnp.float32).tiny,
            -0.0,
            0.5,
            1.0,
            jnp.nextafter(jnp.float32(1), jnp.inf),
            2.0,
            jnp.inf,
            jnp.nan,
        ]
    )

    result = bernoulli_logpmf(values, 0.4)

    assert jnp.all(jnp.isneginf(result[jnp.array([0, 1, 2, 4, 6, 7, 8])]))
    assert jnp.all(jnp.isfinite(result[jnp.array([3, 5])]))
    assert jnp.isnan(result[9])


def test_bernoulli_logpmf_rejects_invalid_probability_before_support() -> None:
    probabilities = jnp.array([-jnp.inf, -0.1, 1.1, jnp.inf, jnp.nan])

    result = bernoulli_logpmf(2, probabilities)

    assert jnp.all(jnp.isnan(result))


def test_bernoulli_sums_broadcast_log_masses() -> None:
    values = jnp.array([1, 0, 1, 1, 0])
    probability = jnp.asarray(0.3)
    expected = 3 * jnp.log(probability) + 2 * jnp.log1p(-probability)

    result = bernoulli(values, probability)

    assert result.shape == ()
    assert jnp.allclose(result, expected)


def test_bernoulli_empty_batch_returns_scalar_zero() -> None:
    values = jnp.empty((0,), dtype=jnp.int32)

    assert bernoulli(values, 0.4) == 0
    assert jax.jit(bernoulli)(values, -1.0) == 0


def test_bernoulli_probability_derivatives_match_closed_form() -> None:
    values = jnp.array([0.0, 1.0])
    probabilities = jnp.array([0.2, 0.8])
    expected_gradient = jnp.diag(values / probabilities - (1 - values) / (1 - probabilities))
    expected_hessian = jnp.diag(-values / jnp.square(probabilities) - (1 - values) / jnp.square(1 - probabilities))

    def evaluate(current_probabilities):
        return bernoulli_logpmf(values, current_probabilities)

    forward_gradient = jax.jit(jax.jacfwd(evaluate))(probabilities)
    reverse_gradient = jax.jit(jax.jacrev(evaluate))(probabilities)
    hessian = jax.jit(jax.jacfwd(jax.jacrev(lambda current: jnp.sum(evaluate(current)))))(probabilities)

    assert jnp.allclose(forward_gradient, expected_gradient)
    assert jnp.allclose(reverse_gradient, expected_gradient)
    assert jnp.allclose(hessian, expected_hessian)


def test_bernoulli_endpoint_gradients_do_not_use_impossible_log_branches() -> None:
    values = jnp.array([0.0, 1.0])
    probabilities = jnp.array([0.0, 1.0])
    expected = jnp.diag(jnp.array([-1.0, 1.0]))

    def evaluate(current_probabilities):
        return bernoulli_logpmf(values, current_probabilities)

    assert jnp.array_equal(jax.jit(jax.jacfwd(evaluate))(probabilities), expected)
    assert jnp.array_equal(jax.jit(jax.jacrev(evaluate))(probabilities), expected)


@pytest.mark.parametrize(
    "function, reference", [(bernoulli_logcdf, stats.bernoulli.logcdf), (bernoulli_logsf, stats.bernoulli.logsf)]
)
def test_bernoulli_log_tails_match_scipy(function, reference) -> None:
    values = np.array([[-np.inf], [-1.0], [0.0], [0.5], [1.0], [2.0], [np.inf], [np.nan]])
    probabilities = np.array([0.0, 0.2, 0.8, 1.0], dtype=np.float32)
    expected = reference(values, probabilities.astype(np.float64))

    result = function(values, probabilities)
    compiled = jax.jit(function)(values, probabilities)
    vectorized = jax.jit(jax.vmap(lambda value: function(value, probabilities)))(values[:, 0])

    assert result.shape == (8, 4)
    for actual in (result, compiled, vectorized):
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=0, equal_nan=True)


def test_bernoulli_log_tails_match_public_jax_and_are_complements() -> None:
    values = jnp.array([[-jnp.inf], [-1.0], [0.0], [0.5], [1.0], [jnp.inf]])
    probabilities = jnp.array([0.0, 0.2, 0.8, 1.0])
    expected_cdf = jax_bernoulli_distribution.cdf(values, probabilities)

    logcdf = bernoulli_logcdf(values, probabilities)
    logsf = bernoulli_logsf(values, probabilities)

    np.testing.assert_allclose(jnp.exp(logcdf), expected_cdf, rtol=3e-6, atol=0)
    np.testing.assert_allclose(jnp.exp(logsf), 1 - expected_cdf, rtol=3e-6, atol=0)
    np.testing.assert_allclose(jnp.logaddexp(logcdf, logsf), 0.0, atol=2e-7)


@pytest.mark.parametrize("function", [bernoulli_logcdf, bernoulli_logsf])
def test_bernoulli_log_tails_reject_invalid_probabilities_before_threshold(function) -> None:
    values = jnp.array([[-jnp.inf], [-1.0], [0.0], [0.5], [1.0], [jnp.inf]])
    probabilities = jnp.array([-jnp.inf, -0.1, 1.1, jnp.inf, jnp.nan])

    assert jnp.all(jnp.isnan(jax.jit(function)(values, probabilities)))


@pytest.mark.parametrize("function", [bernoulli_logcdf, bernoulli_logsf])
def test_bernoulli_log_tail_derivatives_match_closed_form(function) -> None:
    values = jnp.array([-1.0, 0.0, 0.5, 1.0])
    probability = jnp.asarray(0.3)
    p = float(probability)
    slope = -1 / (1 - p) if function is bernoulli_logcdf else 1 / p
    curvature = -1 / (1 - p) ** 2 if function is bernoulli_logcdf else -1 / p**2
    expected_gradient = jnp.array([0.0, slope, slope, 0.0])
    expected_curvature = jnp.array([0.0, curvature, curvature, 0.0])

    def evaluate(current_probability):
        return function(values, current_probability)

    forward = jax.jit(jax.jacfwd(evaluate))(probability)
    reverse = jax.jit(jax.jacrev(evaluate))(probability)
    second = jax.jit(jax.jacfwd(jax.jacrev(evaluate)))(probability)

    np.testing.assert_allclose(forward, expected_gradient, rtol=3e-6, atol=0)
    np.testing.assert_allclose(reverse, expected_gradient, rtol=3e-6, atol=0)
    np.testing.assert_allclose(second, expected_curvature, rtol=3e-6, atol=0)


@pytest.mark.parametrize("function", [bernoulli_logcdf, bernoulli_logsf])
@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_bernoulli_constant_tail_gradients_remain_zero_at_probability_endpoints(function, probability) -> None:
    values = jnp.array([-jnp.inf, -1.0, 1.0, jnp.inf])

    def evaluate(current_probability):
        return function(values, current_probability)

    assert jnp.array_equal(jax.jit(jax.jacfwd(evaluate))(probability), jnp.zeros(4))
    assert jnp.array_equal(jax.jit(jax.jacrev(evaluate))(probability), jnp.zeros(4))


@pytest.mark.parametrize(
    "function, probability, expected", [(bernoulli_logcdf, 0.0, -1.0), (bernoulli_logsf, 1.0, 1.0)]
)
def test_bernoulli_certain_tail_has_correct_probability_derivative(function, probability, expected) -> None:
    assert jax.jit(jax.grad(lambda p: function(0.5, p)))(probability) == expected


def test_bernoulli_log_tails_preserve_small_probabilities() -> None:
    probabilities = np.array([1e-30, 1e-10, 0.5, np.nextafter(np.float32(1), np.float32(0))], dtype=np.float32)
    expected_logcdf = np.log1p(-probabilities.astype(np.float64))
    expected_logsf = np.log(probabilities.astype(np.float64))

    np.testing.assert_allclose(jax.jit(bernoulli_logcdf)(0.5, probabilities), expected_logcdf, rtol=3e-6, atol=0)
    np.testing.assert_allclose(jax.jit(bernoulli_logsf)(0.5, probabilities), expected_logsf, rtol=3e-6, atol=0)


@pytest.mark.parametrize("function", [bernoulli_logcdf, bernoulli_logsf])
def test_bernoulli_log_tails_keep_parameter_dtype_and_empty_shape(function) -> None:
    values = jnp.asarray([0, 1])

    assert function(values, jnp.float16(0.3)).dtype == jnp.dtype(jnp.float32)
    assert function(values, jnp.float32(0.3)).dtype == jnp.dtype(jnp.float32)
    assert function(jnp.empty((0, 1)), jnp.array([0.2, 0.8])).shape == (0, 2)
    if jax.enable_x64.value:
        assert function(values.astype(jnp.float64), jnp.float32(0.3)).dtype == jnp.dtype(jnp.float32)
        assert function(values, jnp.float64(0.3)).dtype == jnp.dtype(jnp.float64)


@pytest.mark.parametrize("function", [bernoulli_logcdf, bernoulli_logsf])
@pytest.mark.parametrize("arguments, name", [((0.5j, 0.3), "value"), ((0.5, 0.3j), "probability")])
def test_bernoulli_log_tails_reject_complex_arguments(function, arguments, name) -> None:
    with pytest.raises(TypeError, match=name):
        function(*arguments)


@pytest.mark.parametrize(
    "function, probability_function, reference",
    [
        (bernoulli_logit_logcdf, bernoulli_logcdf, stats.bernoulli.logcdf),
        (bernoulli_logit_logsf, bernoulli_logsf, stats.bernoulli.logsf),
    ],
)
def test_bernoulli_logit_tails_match_scipy_and_probability_form(function, probability_function, reference) -> None:
    values = jnp.array([[-jnp.inf], [-1.0], [0.0], [0.5], [1.0], [2.0], [jnp.inf], [jnp.nan]])
    logits = jnp.array([-3.0, 0.0, 2.0])
    probabilities = special.expit(np.asarray(logits, dtype=np.float64))
    expected = reference(np.asarray(values), probabilities)

    result = function(values, logits)
    compiled = jax.jit(function)(values, logits)
    vectorized = jax.jit(jax.vmap(lambda x: function(x, logits)))(values[:, 0])
    probability_result = probability_function(values, jax.nn.sigmoid(logits))

    for actual in (result, compiled, vectorized, probability_result):
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=0, equal_nan=True)


@pytest.mark.parametrize("function, direction", [(bernoulli_logit_logcdf, -1), (bernoulli_logit_logsf, 1)])
def test_bernoulli_logit_tails_match_log_expit_at_extreme_logits(function, direction) -> None:
    logits = jnp.array([-jnp.inf, -1000.0, -30.0, 0.0, 30.0, 1000.0, jnp.inf])
    expected = special.log_expit(direction * np.asarray(logits, dtype=np.float64))

    np.testing.assert_allclose(jax.jit(function)(0.5, logits), expected, rtol=3e-6, atol=0)


@pytest.mark.parametrize("function, direction", [(bernoulli_logit_logcdf, -1), (bernoulli_logit_logsf, 1)])
def test_bernoulli_logit_tail_derivatives_match_closed_form(function, direction) -> None:
    logits = jnp.array([-jnp.inf, -1000.0, -30.0, -2.0, 0.0, 2.0, 30.0, 1000.0, jnp.inf])
    eta = np.asarray(logits, dtype=np.float64)
    expected_gradient = direction * special.expit(-direction * eta)
    expected_curvature = -special.expit(eta) * special.expit(-eta)

    def evaluate(current):
        return function(0.5, current)

    forward = jax.jit(jax.vmap(jax.jacfwd(evaluate)))(logits)
    reverse = jax.jit(jax.vmap(jax.grad(evaluate)))(logits)
    curvature = jax.jit(jax.vmap(jax.grad(jax.grad(evaluate))))(logits)

    np.testing.assert_allclose(forward, expected_gradient, rtol=3e-6, atol=0)
    np.testing.assert_allclose(reverse, expected_gradient, rtol=3e-6, atol=0)

    # JAX's logaddexp derivative subtracts logit-sized terms before differentiating again
    roundoff_scale = np.maximum(1, np.abs(np.where(np.isfinite(eta), eta, 0)))
    np.testing.assert_allclose(
        curvature / roundoff_scale,
        expected_curvature / roundoff_scale,
        rtol=3e-6,
        atol=np.finfo(logits.dtype).eps,
    )


@pytest.mark.parametrize("function", [bernoulli_logit_logcdf, bernoulli_logit_logsf])
def test_bernoulli_logit_tails_preserve_constant_branches_at_infinite_logits(function) -> None:
    values = jnp.array([-jnp.inf, -1.0, 1.0, jnp.inf])
    logits = jnp.array([-jnp.inf, jnp.inf, -jnp.inf, jnp.inf])
    expected = (
        jnp.array([-jnp.inf, -jnp.inf, 0.0, 0.0])
        if function is bernoulli_logit_logcdf
        else jnp.array([0.0, 0.0, -jnp.inf, -jnp.inf])
    )

    def evaluate(current):
        return function(values, current)

    np.testing.assert_array_equal(jax.jit(evaluate)(logits), expected)
    np.testing.assert_array_equal(jax.jit(jax.jacfwd(evaluate))(logits), jnp.zeros((4, 4)))
    np.testing.assert_array_equal(jax.jit(jax.jacrev(evaluate))(logits), jnp.zeros((4, 4)))
    assert jnp.all(jnp.isnan(function(values, jnp.nan)))
    with pytest.raises(TypeError, match="value"):
        function(0.5j, 0.0)


def test_bernoulli_logit_logpmf_matches_scipy_log_expit() -> None:
    values = jnp.array([[0], [1]])
    logits = jnp.array([-jnp.inf, -1000.0, -5.0, 0.0, 5.0, 1000.0, jnp.inf])
    signed_logits = np.where(np.asarray(values) == 1, np.asarray(logits), -np.asarray(logits))
    expected = special.log_expit(signed_logits.astype(np.float64))

    result = bernoulli_logit_logpmf(values, logits)

    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=0)


def test_bernoulli_logit_logpmf_handles_invalid_values_and_logits() -> None:
    values = jnp.array([-1.0, 0.0, 0.5, 1.0, 2.0, jnp.nan])

    result = bernoulli_logit_logpmf(values, 0.5)
    invalid_logits = bernoulli_logit_logpmf(0, jnp.nan)

    assert jnp.all(jnp.isneginf(result[jnp.array([0, 2, 4])]))
    assert jnp.all(jnp.isfinite(result[jnp.array([1, 3])]))
    assert jnp.isnan(result[5])
    assert jnp.isnan(invalid_logits)


def test_bernoulli_logit_derivatives_match_closed_form() -> None:
    values = jnp.array([0.0, 1.0])
    logits = jnp.array([-3.0, 2.0])
    probabilities = jax.nn.sigmoid(logits)
    expected_gradient = jnp.diag(values - probabilities)
    expected_hessian = jnp.diag(-probabilities * (1 - probabilities))

    def evaluate(current_logits):
        return bernoulli_logit_logpmf(values, current_logits)

    forward_gradient = jax.jit(jax.jacfwd(evaluate))(logits)
    reverse_gradient = jax.jit(jax.jacrev(evaluate))(logits)
    hessian = jax.jit(jax.jacfwd(jax.jacrev(lambda current: jnp.sum(evaluate(current)))))(logits)

    assert jnp.allclose(forward_gradient, expected_gradient)
    assert jnp.allclose(reverse_gradient, expected_gradient)
    assert jnp.allclose(hessian, expected_hessian)


def test_bernoulli_logit_tail_gradients_match_limiting_values() -> None:
    logits = jnp.array([-jnp.inf, jnp.inf])

    def evaluate_failure(current_logits):
        return bernoulli_logit_logpmf(0, current_logits)

    def evaluate_success(current_logits):
        return bernoulli_logit_logpmf(1, current_logits)

    expected_failure = jnp.diag(jnp.array([0.0, -1.0]))
    expected_success = jnp.diag(jnp.array([1.0, 0.0]))

    assert jnp.array_equal(jax.jacfwd(evaluate_failure)(logits), expected_failure)
    assert jnp.array_equal(jax.jacrev(evaluate_failure)(logits), expected_failure)
    assert jnp.array_equal(jax.jacfwd(evaluate_success)(logits), expected_success)
    assert jnp.array_equal(jax.jacrev(evaluate_success)(logits), expected_success)


def test_bernoulli_logit_sums_log_masses() -> None:
    values = jnp.array([0, 1, 1])
    logits = jnp.array([-2.0, 0.5, 3.0])
    signed_logits = np.where(np.asarray(values) == 1, np.asarray(logits), -np.asarray(logits))
    expected = np.sum(special.log_expit(signed_logits.astype(np.float64)))

    result = bernoulli_logit(values, logits)

    assert result.shape == ()
    assert jnp.allclose(result, expected)


@pytest.mark.skipif(not jax.enable_x64.value, reason="JAX 64-bit mode is disabled")
def test_bernoulli_observations_do_not_control_parameter_dtype() -> None:
    values = jnp.array([0, 1], dtype=jnp.int64)

    assert bernoulli_logpmf(values, jnp.float32(0.4)).dtype == jnp.dtype(jnp.float32)
    assert bernoulli_logit_logpmf(values, jnp.float32(0.2)).dtype == jnp.dtype(jnp.float32)


@pytest.mark.parametrize(
    ("function", "arguments", "argument_name"),
    [
        (bernoulli_logpmf, (0.0 + 0.0j, 0.5), "value"),
        (bernoulli_logpmf, (0, 0.5 + 0.0j), "probability"),
        (bernoulli_logit_logpmf, (0, 0.5 + 0.0j), "logits"),
    ],
)
def test_bernoulli_functions_reject_complex_arguments(function, arguments, argument_name: str) -> None:
    with pytest.raises(TypeError, match=rf"argument '{argument_name}' must have a real numeric dtype, got complex"):
        function(*arguments)


def test_bernoulli_rng_matches_high_precision_draws_and_shape() -> None:
    key = jax.random.key(42)
    probabilities = jnp.array([0.2, 0.8], dtype=jnp.float32)
    expected = jax.random.bernoulli(key, probabilities, shape=(4, 2), mode="high")

    result = bernoulli_rng(key, probabilities, sample_shape=(4,))

    assert result.shape == (4, 2)
    assert result.dtype == jnp.dtype(jnp.int32)
    assert jnp.array_equal(result, expected)


def test_bernoulli_rng_handles_deterministic_probabilities() -> None:
    probabilities = jnp.array([0.0, 1.0])

    result = bernoulli_rng(jax.random.key(0), probabilities, sample_shape=(32,))

    assert jnp.all(result[:, 0] == 0)
    assert jnp.all(result[:, 1] == 1)


def test_bernoulli_rng_matches_expected_means() -> None:
    probabilities = jnp.array([0.2, 0.8])

    samples = bernoulli_rng(jax.random.key(7), probabilities, sample_shape=(50_000,))

    assert jnp.allclose(jnp.mean(samples, axis=0), probabilities, rtol=0, atol=0.01)


def test_bernoulli_logit_rng_draws_the_rare_outcome_directly() -> None:
    key = jax.random.key(5)
    logits = jnp.array([-17.0, 0.0, 17.0])

    result = bernoulli_logit_rng(key, logits, sample_shape=(8,))
    rare_outcomes = jax.random.bernoulli(key, jax.nn.sigmoid(-jnp.abs(logits)), shape=(8, 3), mode="high")
    expected = jnp.where(logits > 0, ~rare_outcomes, rare_outcomes)

    assert jnp.array_equal(result, expected)


@pytest.mark.parametrize(
    ("function", "parameter", "expected"),
    [
        (bernoulli_rng, jnp.float32(1e-12), 0),
        (bernoulli_logit_rng, jnp.float32(-30), 0),
        (bernoulli_logit_rng, jnp.float32(30), 1),
    ],
)
def test_bernoulli_rngs_resolve_probabilities_below_float32_uniform_spacing(function, parameter, expected) -> None:
    key = jax.random.key(780233)

    assert jax.random.uniform(key, dtype=jnp.float32) == 0
    assert function(key, parameter) == expected
    assert jax.jit(function)(key, parameter) == expected


def test_bernoulli_logit_rng_handles_deterministic_logits() -> None:
    logits = jnp.array([-jnp.inf, jnp.inf])

    result = bernoulli_logit_rng(jax.random.key(0), logits, sample_shape=(32,))

    assert jnp.all(result[:, 0] == 0)
    assert jnp.all(result[:, 1] == 1)
