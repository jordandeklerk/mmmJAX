"""Tests against established distribution implementations."""

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy import stats as jax_stats
from scipy import special, stats

import mmmjax
from benchmarks.cases import (
    DISTRIBUTIONS,
    DISTRIBUTIONS_BY_NAME,
    EVENT_DISTRIBUTIONS,
    EVENT_MMM_JAX_FUNCTIONS,
    MMM_JAX_FUNCTIONS,
    PROFILES,
    make_tail_arguments,
)
from benchmarks.references import JAX_REFERENCES


@dataclass(frozen=True)
class _SmoothReferenceCase:
    name: str
    arguments: tuple[jax.Array, ...]
    scipy_logpdf: np.ndarray


_SMOOTH_REFERENCE_CASES = (
    _SmoothReferenceCase(
        name="beta",
        arguments=(jnp.array([0.1, 0.8]), jnp.array([0.5, 5.0]), jnp.array([3.0, 0.8])),
        scipy_logpdf=stats.beta.logpdf([0.1, 0.8], [0.5, 5.0], [3.0, 0.8]),
    ),
    _SmoothReferenceCase(
        name="cauchy",
        arguments=(jnp.array([-2.0, 3.0]), jnp.array([-0.5, 2.0]), jnp.array([0.8, 3.0])),
        scipy_logpdf=stats.cauchy.logpdf([-2.0, 3.0], loc=[-0.5, 2.0], scale=[0.8, 3.0]),
    ),
    _SmoothReferenceCase(
        name="exponential",
        arguments=(jnp.array([0.1, 2.0]), jnp.array([0.5, 3.0])),
        scipy_logpdf=stats.expon.logpdf([0.1, 2.0], scale=1 / np.array([0.5, 3.0])),
    ),
    _SmoothReferenceCase(
        name="gamma",
        arguments=(jnp.array([0.1, 2.0]), jnp.array([0.5, 5.0]), jnp.array([0.8, 3.0])),
        scipy_logpdf=stats.gamma.logpdf([0.1, 2.0], [0.5, 5.0], scale=1 / np.array([0.8, 3.0])),
    ),
    _SmoothReferenceCase(
        name="half_normal",
        arguments=(jnp.array([0.25, 2.0]), jnp.array([0.5, 3.0])),
        scipy_logpdf=stats.halfnorm.logpdf([0.25, 2.0], scale=[0.5, 3.0]),
    ),
    _SmoothReferenceCase(
        name="inverse_gamma",
        arguments=(jnp.array([0.1, 2.0]), jnp.array([0.5, 5.0]), jnp.array([0.8, 3.0])),
        scipy_logpdf=stats.invgamma.logpdf([0.1, 2.0], [0.5, 5.0], scale=[0.8, 3.0]),
    ),
    _SmoothReferenceCase(
        name="laplace",
        arguments=(jnp.array([-2.0, 3.0]), jnp.array([-0.5, 2.0]), jnp.array([0.8, 3.0])),
        scipy_logpdf=stats.laplace.logpdf([-2.0, 3.0], loc=[-0.5, 2.0], scale=[0.8, 3.0]),
    ),
    _SmoothReferenceCase(
        name="lognormal",
        arguments=(jnp.array([0.1, 4.0]), jnp.array([-0.5, 1.0]), jnp.array([0.8, 0.5])),
        scipy_logpdf=stats.lognorm.logpdf(
            [0.1, 4.0],
            [0.8, 0.5],
            scale=np.exp([-0.5, 1.0]),
        ),
    ),
    _SmoothReferenceCase(
        name="normal",
        arguments=(jnp.array([-2.0, 3.0]), jnp.array([-0.5, 2.0]), jnp.array([0.8, 3.0])),
        scipy_logpdf=stats.norm.logpdf([-2.0, 3.0], loc=[-0.5, 2.0], scale=[0.8, 3.0]),
    ),
    _SmoothReferenceCase(
        name="student_t",
        arguments=(
            jnp.array([-2.0, 3.0]),
            jnp.array([3.0, 10.0]),
            jnp.array([-0.5, 2.0]),
            jnp.array([0.8, 3.0]),
        ),
        scipy_logpdf=stats.t.logpdf(
            [-2.0, 3.0],
            [3.0, 10.0],
            loc=[-0.5, 2.0],
            scale=[0.8, 3.0],
        ),
    ),
    _SmoothReferenceCase(
        name="uniform",
        arguments=(jnp.array([-0.5, 1.0]), jnp.array([-1.0, 0.0]), jnp.array([1.0, 3.0])),
        scipy_logpdf=stats.uniform.logpdf([-0.5, 1.0], loc=[-1.0, 0.0], scale=[2.0, 3.0]),
    ),
)


def test_jax_references_cover_every_benchmark_distribution() -> None:
    distributions = (*DISTRIBUTIONS, *EVENT_DISTRIBUTIONS)

    assert set(JAX_REFERENCES) == {distribution.name for distribution in distributions}


def test_benchmark_sampling_capabilities_match_jax_references() -> None:
    for distribution in DISTRIBUTIONS:
        assert (JAX_REFERENCES[distribution.name].rng is not None) == distribution.supports_sampling

    for distribution in EVENT_DISTRIBUTIONS:
        assert JAX_REFERENCES[distribution.name].rng is not None


def test_benchmark_tail_capabilities_match_jax_references() -> None:
    for distribution in DISTRIBUTIONS:
        reference = JAX_REFERENCES[distribution.name]

        assert (reference.logcdf is not None) == distribution.supports_tail_inputs
        assert (reference.logsf is not None) == distribution.supports_tail_inputs


def test_mmmjax_benchmarks_resolve_the_current_public_api() -> None:
    for distribution in DISTRIBUTIONS:
        functions = MMM_JAX_FUNCTIONS[distribution.name]
        log_probability_name = f"{distribution.name}_{distribution.log_probability_operation}"

        assert functions.elementwise_log_probability is getattr(mmmjax, log_probability_name)
        assert functions.summed_log_probability is getattr(mmmjax, distribution.name)
        if distribution.supports_sampling:
            assert functions.rng is getattr(mmmjax, f"{distribution.name}_rng")
        else:
            assert functions.rng is None

        if distribution.supports_tail_inputs:
            assert functions.logcdf is getattr(mmmjax, f"{distribution.name}_logcdf")
            assert functions.logsf is getattr(mmmjax, f"{distribution.name}_logsf")
        else:
            assert functions.logcdf is None
            assert functions.logsf is None

    for distribution in EVENT_DISTRIBUTIONS:
        functions = EVENT_MMM_JAX_FUNCTIONS[distribution.name]
        log_probability_name = f"{distribution.name}_{distribution.log_probability_operation}"

        assert functions.elementwise_log_probability is getattr(mmmjax, log_probability_name)
        assert functions.summed_log_probability is getattr(mmmjax, distribution.name)
        assert functions.rng is getattr(mmmjax, f"{distribution.name}_rng")


def test_dirichlet_log_probability_reference_matches_public_jax() -> None:
    value = jnp.array([[0.2, 0.3, 0.5], [0.1, 0.7, 0.2]])
    concentration = jnp.array([1.5, 2.5, 3.5])
    reference = JAX_REFERENCES["dirichlet"].elementwise_log_probability

    result = reference(value, concentration)
    expected = jax_stats.dirichlet.logpdf(jnp.moveaxis(value, -1, 0), concentration)

    assert jnp.array_equal(result, expected)


def test_truncated_normal_log_probability_reference_uses_natural_bounds() -> None:
    value = jnp.array([-0.5, 0.25])
    location = jnp.array([0.0, 0.5])
    scale = jnp.array([1.0, 1.5])
    lower = jnp.array([-1.0, -0.75])
    upper = jnp.array([1.25, 2.0])
    reference = JAX_REFERENCES["truncated_normal"].elementwise_log_probability

    result = reference(value, location, scale, lower, upper)
    expected = jax_stats.truncnorm.logpdf(
        value,
        (lower - location) / scale,
        (upper - location) / scale,
        loc=location,
        scale=scale,
    )

    assert jnp.array_equal(result, expected)


@pytest.mark.slow
def test_dirichlet_log_probability_reference_batches_concentrations() -> None:
    positive_values = jnp.linspace(0.5, 1.5, 2 * 3 * 4).reshape(2, 3, 4)
    value = positive_values / jnp.sum(positive_values, axis=-1, keepdims=True)
    concentration = jnp.linspace(0.5, 3.0, 3 * 4).reshape(3, 4)
    reference = JAX_REFERENCES["dirichlet"].elementwise_log_probability

    result = reference(value, concentration)
    expected = jnp.stack(
        [
            jax_stats.dirichlet.logpdf(jnp.moveaxis(value[:, index], -1, 0), concentration[index])
            for index in range(concentration.shape[0])
        ],
        axis=-1,
    )

    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)

    result_gradient = jax.grad(lambda alpha: jnp.sum(reference(value, alpha)))(concentration)
    expected_gradient = jax.grad(
        lambda alpha: sum(
            jnp.sum(jax_stats.dirichlet.logpdf(jnp.moveaxis(value[:, index], -1, 0), alpha[index]))
            for index in range(alpha.shape[0])
        )
    )(concentration)

    np.testing.assert_allclose(result_gradient, expected_gradient, rtol=3e-6, atol=3e-6)


@pytest.mark.slow
def test_dirichlet_log_probability_reference_restores_multiple_batch_axes() -> None:
    positive_values = jnp.linspace(0.5, 1.5, 2 * 3 * 2 * 3 * 4).reshape(2, 3, 2, 3, 4)
    value = positive_values / jnp.sum(positive_values, axis=-1, keepdims=True)
    concentration = jnp.linspace(0.5, 3.0, 2 * 3 * 4).reshape(2, 3, 4)
    reference = JAX_REFERENCES["dirichlet"].elementwise_log_probability

    result = reference(value, concentration)
    expected = np.empty((2, 3, 2, 3), dtype=np.float32)
    for first_batch_index in range(concentration.shape[0]):
        for second_batch_index in range(concentration.shape[1]):
            expected[:, :, first_batch_index, second_batch_index] = jax_stats.dirichlet.logpdf(
                jnp.moveaxis(value[:, :, first_batch_index, second_batch_index], -1, 0),
                concentration[first_batch_index, second_batch_index],
            )

    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)


def test_dirichlet_rng_reference_matches_public_jax() -> None:
    key = jax.random.key(0)
    concentration = jnp.linspace(0.5, 3.0, 3 * 4).reshape(3, 4)
    reference = JAX_REFERENCES["dirichlet"].rng

    result = reference(key, concentration, sample_shape=(2,))
    expected = jax.random.dirichlet(
        key,
        concentration,
        shape=(2, 3),
        dtype=concentration.dtype,
    )

    assert jnp.array_equal(result, expected)


def test_multinomial_log_probability_references_match_public_operations() -> None:
    values = jnp.array([[[2, 1, 3]], [[1, 4, 1]]])
    probabilities = jnp.array(
        [
            [0.2, 0.3, 0.5],
            [0.1, 0.25, 0.65],
            [0.4, 0.4, 0.2],
            [0.6, 0.1, 0.3],
        ]
    )
    logits = jnp.log(probabilities)
    probability_reference = JAX_REFERENCES["multinomial"].elementwise_log_probability
    logit_reference = JAX_REFERENCES["multinomial_logit"].elementwise_log_probability

    probability_result = probability_reference(values, probabilities)
    logit_result = logit_reference(values, logits)
    expected = np.array(
        [
            [
                stats.multinomial.logpmf(value[0], n=np.sum(value), p=probability)
                for probability in np.asarray(probabilities)
            ]
            for value in np.asarray(values)
        ]
    )
    public_jax = jax_stats.multinomial.logpmf(
        values[0, 0],
        jnp.sum(values[0, 0]),
        probabilities[0],
    )

    np.testing.assert_allclose(probability_result, expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(logit_result, expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(probability_result[0, 0], public_jax, rtol=3e-6, atol=3e-6)


def test_multinomial_log_probability_reference_gradients_match_closed_form() -> None:
    values = jnp.array([[2, 1, 3], [1, 4, 1]])
    probabilities = jnp.array([0.2, 0.3, 0.5])
    logits = jnp.log(probabilities)
    category_counts = jnp.sum(values, axis=0)
    total_count = jnp.sum(values)

    probability_gradient = jax.grad(JAX_REFERENCES["multinomial"].summed_log_probability, argnums=1)(
        values,
        probabilities,
    )
    logit_gradient = jax.grad(JAX_REFERENCES["multinomial_logit"].summed_log_probability, argnums=1)(
        values,
        logits,
    )

    np.testing.assert_allclose(probability_gradient, category_counts / probabilities, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(
        logit_gradient,
        category_counts - total_count * probabilities,
        rtol=3e-6,
        atol=3e-6,
    )


@pytest.mark.slow
def test_multinomial_rng_references_match_public_jax() -> None:
    key = jax.random.key(0)
    probabilities = jnp.array([[0.2, 0.3, 0.5], [0.1, 0.25, 0.65]])
    logits = jnp.log(probabilities)
    trials = jnp.array([5, 11])
    probability_reference = JAX_REFERENCES["multinomial"].rng
    logit_reference = JAX_REFERENCES["multinomial_logit"].rng

    probability_result = probability_reference(key, probabilities, trials, sample_shape=(4,))
    logit_result = logit_reference(key, logits, trials, sample_shape=(4,))
    expected_probability = jax.random.multinomial(
        key,
        trials,
        probabilities,
        shape=(4, 2, 3),
        dtype=probabilities.dtype,
    ).astype(jnp.int32)
    logit_probabilities = jax.nn.softmax(logits, axis=-1)
    expected_logit = jax.random.multinomial(
        key,
        trials,
        logit_probabilities,
        shape=(4, 2, 3),
        dtype=logits.dtype,
    ).astype(jnp.int32)

    assert jnp.array_equal(probability_result, expected_probability)
    assert jnp.array_equal(logit_result, expected_logit)
    assert jnp.array_equal(jnp.sum(probability_result, axis=-1), jnp.broadcast_to(trials, (4, 2)))
    assert jnp.array_equal(jnp.sum(logit_result, axis=-1), jnp.broadcast_to(trials, (4, 2)))


def test_bernoulli_log_probability_references_match_public_operations() -> None:
    values = jnp.array([[0], [1]])
    probabilities = jnp.array([0.0, 0.2, 0.8, 1.0])
    logits = jnp.array([-17.0, 0.0, 17.0])

    probability_reference = JAX_REFERENCES["bernoulli"]
    logit_reference = JAX_REFERENCES["bernoulli_logit"]

    expected_probability = jax_stats.bernoulli.logpmf(values, probabilities)
    expected_logits = special.log_expit(
        np.where(np.asarray(values) == 1, np.asarray(logits), -np.asarray(logits)).astype(np.float64)
    )

    assert jnp.array_equal(
        probability_reference.elementwise_log_probability(values, probabilities),
        expected_probability,
    )
    np.testing.assert_allclose(
        logit_reference.elementwise_log_probability(values, logits),
        expected_logits,
        rtol=3e-6,
        atol=0,
    )


@pytest.mark.parametrize("name", ["bernoulli", "bernoulli_logit"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
@pytest.mark.parametrize("input_set", ["ordinary", "tail"])
@pytest.mark.parametrize("profile_name", ["vector", "channel_prior"])
def test_bernoulli_benchmark_tails_match_scipy_and_jax(name, operation, input_set, profile_name) -> None:
    profile = PROFILES[profile_name]
    dtype = jnp.asarray(0.0).dtype
    values, parameter = make_tail_arguments(DISTRIBUTIONS_BY_NAME[name], profile, input_set, operation, dtype)
    implementation = getattr(mmmjax, f"{name}_{operation}")
    reference = getattr(JAX_REFERENCES[name], operation)
    assert reference is not None
    assert values.shape == profile.value_shape
    assert parameter.shape == profile.parameter_shape

    parameter64 = np.asarray(parameter, dtype=np.float64)
    if name == "bernoulli_logit":
        # log_expit avoids rounding away tiny failure probabilities in the SciPy oracle
        expected_log = special.log_expit(-parameter64 if operation == "logcdf" else parameter64)
        expected_gradient = -special.expit(parameter64) if operation == "logcdf" else special.expit(-parameter64)
    else:
        expected_log = getattr(stats.bernoulli, operation)(0, parameter64)
        expected_gradient = -1 / (1 - parameter64) if operation == "logcdf" else 1 / parameter64

    expected = np.broadcast_to(expected_log, profile.value_shape)
    expected_gradient = expected_gradient * math.prod(profile.sample_shape)
    result = jax.jit(implementation)(values, parameter)
    jax_result = jax.jit(reference)(values, parameter)

    (gradient,) = _tail_gradient(implementation, values, (), (parameter,))
    (jax_gradient,) = _tail_gradient(reference, values, (), (parameter,))

    _assert_close(result, expected)
    _assert_close(result, jax_result)
    _assert_close(gradient, expected_gradient)
    _assert_close(gradient, jax_gradient)
    if input_set == "tail":
        assert np.all(np.isfinite(expected))
        assert np.all(expected < -3.9)
        assert np.min(expected) < (
            -15 if name == "bernoulli" and operation == "logcdf" and dtype == jnp.float32 else -31
        )


@pytest.mark.slow
def test_bernoulli_rng_references_match_public_operations() -> None:
    probabilities = jnp.array([0.0, 0.2, 0.8, 1.0])
    logits = jnp.array([-17.0, 0.0, 17.0])
    key = jax.random.key(0)

    probability_reference = JAX_REFERENCES["bernoulli"]
    logit_reference = JAX_REFERENCES["bernoulli_logit"]

    expected_probability_samples = jax.random.bernoulli(
        key,
        probabilities,
        shape=(4, 4),
        mode="high",
    ).astype(jnp.int32)
    categorical_logits = jnp.stack((jnp.zeros_like(logits), logits), axis=-1)
    expected_logit_samples = jax.random.categorical(
        key,
        categorical_logits,
        shape=(4, 3),
        mode="high",
    ).astype(jnp.int32)

    assert jnp.array_equal(
        probability_reference.rng(key, probabilities, sample_shape=(4,)),
        expected_probability_samples,
    )
    assert jnp.array_equal(
        logit_reference.rng(key, logits, sample_shape=(4,)),
        expected_logit_samples,
    )


def test_binomial_log_probability_references_match_public_operations() -> None:
    values = jnp.array([[0], [4], [7], [20]])
    trials = jnp.asarray(20.0)
    probabilities = jnp.array([0.2, 0.35, 0.8])
    logits = jnp.array([-2.0, -0.6, 2.0])

    probability_reference = JAX_REFERENCES["binomial"]
    logit_reference = JAX_REFERENCES["binomial_logit"]

    expected_probability = jax_stats.binom.logpmf(values, trials, probabilities)
    expected_logits = jax_stats.binom.logpmf(values, trials, jax.nn.sigmoid(logits))

    assert jnp.array_equal(
        probability_reference.elementwise_log_probability(values, trials, probabilities),
        expected_probability,
    )
    assert jnp.allclose(
        logit_reference.elementwise_log_probability(values, trials, logits),
        expected_logits,
        rtol=3e-6,
        atol=3e-6,
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", ["binomial", "binomial_logit"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
@pytest.mark.parametrize("input_set", ["ordinary", "tail"])
@pytest.mark.parametrize("profile_name", ["vector", "likelihood", "channel_prior"])
def test_binomial_benchmark_tails_match_scipy_and_jax(name, operation, input_set, profile_name) -> None:
    profile = PROFILES[profile_name]
    distribution = DISTRIBUTIONS_BY_NAME[name]
    dtype = jnp.asarray(0.0).dtype
    values, trials, parameter = make_tail_arguments(distribution, profile, input_set, operation, dtype)
    implementation = getattr(mmmjax, f"{name}_{operation}")
    reference = getattr(JAX_REFERENCES[name], operation)
    assert reference is not None
    assert values.shape == profile.value_shape
    assert trials.shape == parameter.shape == profile.parameter_shape
    assert distribution.gradient_argnums == (2,)

    parameter64 = np.asarray(parameter, dtype=np.float64)
    probability = special.expit(parameter64) if name == "binomial_logit" else parameter64
    counts = np.floor(np.asarray(values, dtype=np.float64))
    n = np.asarray(trials, dtype=np.float64)
    expected = getattr(stats.binom, operation)(counts, n, probability)

    # Differentiating the finite Binomial sum leaves +/- n times the Binomial(n-1, p) mass
    expected_gradient = np.exp(np.log(n) + stats.binom.logpmf(counts, n - 1, probability) - expected)
    if operation == "logcdf":
        expected_gradient = -expected_gradient
    if name == "binomial_logit":
        expected_gradient *= probability * special.expit(-parameter64)
    expected_gradient = expected_gradient.sum(axis=tuple(range(len(profile.sample_shape))))

    result = jax.jit(implementation)(values, trials, parameter)
    jax_result = jax.jit(reference)(values, trials, parameter)

    (gradient,) = _tail_gradient(implementation, values, (trials,), (parameter,))
    (jax_gradient,) = _tail_gradient(reference, values, (trials,), (parameter,))
    forward = _tail_directional_derivative(implementation, values, (trials,), (parameter,))

    # Native float32 Beta normalization and derivatives lose precision at these trial counts
    tolerance = 5e-11 if jax.enable_x64.value else 1e-4
    jax_tolerance = 5e-11 if jax.enable_x64.value else 5e-5
    np.testing.assert_allclose(result, expected, rtol=tolerance, atol=0)
    np.testing.assert_allclose(result, jax_result, rtol=jax_tolerance, atol=0)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=tolerance, atol=0)
    np.testing.assert_allclose(gradient, jax_gradient, rtol=jax_tolerance, atol=0)
    np.testing.assert_allclose(forward, expected_gradient.sum(), rtol=tolerance, atol=0)
    if input_set == "tail":
        assert np.all(np.isfinite(expected))
        assert np.all(expected < -4)
        assert np.min(expected) < -34
        assert np.all((values > 0) & (values < trials - 1))


def test_binomial_rng_references_match_public_operations() -> None:
    trials = jnp.array([20.0, 100.0])
    probabilities = jnp.array([0.2, 0.8])
    logits = jnp.array([-2.0, 2.0])
    key = jax.random.key(0)

    probability_reference = JAX_REFERENCES["binomial"]
    logit_reference = JAX_REFERENCES["binomial_logit"]

    expected_probability_samples = jax.random.binomial(
        key,
        trials,
        probabilities,
        shape=(4, 2),
        dtype=jnp.float32,
    ).astype(jnp.int32)
    rare_probability = jnp.exp(jax.nn.log_sigmoid(-jnp.abs(logits)))
    rare_outcomes = jax.random.binomial(
        key,
        trials,
        rare_probability,
        shape=(4, 2),
        dtype=jnp.float32,
    )
    expected_logit_samples = jnp.where(logits > 0, trials - rare_outcomes, rare_outcomes).astype(jnp.int32)

    assert jnp.array_equal(
        probability_reference.rng(key, trials, probabilities, sample_shape=(4,)),
        expected_probability_samples,
    )
    assert jnp.array_equal(
        logit_reference.rng(key, trials, logits, sample_shape=(4,)),
        expected_logit_samples,
    )


def test_categorical_log_probability_references_match_public_operations() -> None:
    values = jnp.array([[0], [2]])
    probabilities = jnp.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.4, 0.3, 0.2, 0.1],
            [0.25, 0.25, 0.25, 0.25],
        ]
    )
    logits = jnp.log(probabilities) + jnp.array([[10.0], [-5.0], [2.0]])
    indicators = jax.nn.one_hot(values, probabilities.shape[-1])

    probability_reference = JAX_REFERENCES["categorical"]
    logit_reference = JAX_REFERENCES["categorical_logit"]
    expected_probability = jnp.sum(indicators * jnp.log(probabilities), axis=-1)
    expected_logits = jnp.sum(indicators * jax.nn.log_softmax(logits, axis=-1), axis=-1)

    assert jnp.array_equal(
        probability_reference.elementwise_log_probability(values, probabilities),
        expected_probability,
    )
    assert jnp.array_equal(
        logit_reference.elementwise_log_probability(values, logits),
        expected_logits,
    )


def test_categorical_rng_references_match_public_operations() -> None:
    key = jax.random.key(0)
    probabilities = jnp.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
    logits = jnp.array([[2.0, -1.0, 0.5, 0.0], [-4.0, 3.0, 1.0, 2.0]])

    probability_reference = JAX_REFERENCES["categorical"]
    logit_reference = JAX_REFERENCES["categorical_logit"]
    expected_probability_samples = jax.random.categorical(
        key,
        jnp.log(probabilities),
        shape=(4, 2),
        mode="high",
    ).astype(jnp.int32)
    expected_logit_samples = jax.random.categorical(
        key,
        logits,
        shape=(4, 2),
        mode="high",
    ).astype(jnp.int32)

    assert jnp.array_equal(
        probability_reference.rng(key, probabilities, sample_shape=(4,)),
        expected_probability_samples,
    )
    assert jnp.array_equal(
        logit_reference.rng(key, logits, sample_shape=(4,)),
        expected_logit_samples,
    )


def test_negative_binomial_log_probability_references_match_jax_and_scipy() -> None:
    values = jnp.array([[0], [1], [4], [12]])
    means = jnp.array([0.2, 1.0, 4.5, 20.0])
    log_means = jnp.array([-2.0, 0.0, 1.5, 3.0])
    concentrations = jnp.array([0.5, 1.0, 2.5, 10.0])

    mean_reference = JAX_REFERENCES["negative_binomial"]
    log_mean_reference = JAX_REFERENCES["negative_binomial_log"]
    mean_probability = concentrations / (concentrations + means)
    log_mean_probability = jax.nn.sigmoid(jnp.log(concentrations) - log_means)
    mean_result = mean_reference.elementwise_log_probability(values, means, concentrations)
    log_mean_result = log_mean_reference.elementwise_log_probability(values, log_means, concentrations)

    assert jnp.array_equal(
        mean_result,
        jax_stats.nbinom.logpmf(values, concentrations, mean_probability),
    )
    assert jnp.array_equal(
        log_mean_result,
        jax_stats.nbinom.logpmf(values, concentrations, log_mean_probability),
    )
    np.testing.assert_allclose(
        mean_result,
        stats.nbinom.logpmf(values, concentrations, mean_probability),
        rtol=3e-6,
        atol=3e-6,
    )
    np.testing.assert_allclose(
        log_mean_result,
        stats.nbinom.logpmf(values, concentrations, log_mean_probability),
        rtol=3e-6,
        atol=3e-6,
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", ["negative_binomial", "negative_binomial_log"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
@pytest.mark.parametrize("input_set", ["ordinary", "tail"])
@pytest.mark.parametrize("profile_name", ["vector", "likelihood", "channel_prior"])
def test_negative_binomial_benchmark_tails_match_scipy_and_jax(name, operation, input_set, profile_name) -> None:
    profile = PROFILES[profile_name]
    distribution = DISTRIBUTIONS_BY_NAME[name]
    dtype = jnp.asarray(0.0).dtype
    values, parameter, concentration = make_tail_arguments(distribution, profile, input_set, operation, dtype)
    implementation = getattr(mmmjax, f"{name}_{operation}")
    reference = getattr(JAX_REFERENCES[name], operation)
    assert reference is not None
    assert values.shape == profile.value_shape
    assert parameter.shape == concentration.shape == profile.parameter_shape
    assert distribution.gradient_argnums == (1, 2)

    counts = np.floor(np.asarray(values, dtype=np.float64))
    parameters = np.stack([np.asarray(parameter, dtype=np.float64), np.asarray(concentration, dtype=np.float64)])

    def scipy_log_probability(parameters):
        location, phi = parameters
        mean = np.exp(location) if name == "negative_binomial_log" else location
        return getattr(stats.nbinom, operation)(counts, phi, phi / (phi + mean))

    expected = scipy_log_probability(parameters)
    expected_gradients = []
    for index in range(2):
        # Difference SciPy's independently implemented tail rather than JAX's missing shape derivative
        offset = np.zeros_like(parameters)
        offset[index] = np.maximum(1.0, np.abs(parameters[index])) * 1e-4
        shifted = [scipy_log_probability(parameters + multiplier * offset) for multiplier in (-2, -1, 1, 2)]
        derivative = (shifted[0] - 8 * shifted[1] + 8 * shifted[2] - shifted[3]) / (12 * offset[index])
        expected_gradients.append(derivative.sum(axis=tuple(range(len(profile.sample_shape)))))

    result = jax.jit(implementation)(values, parameter, concentration)
    jax_result = jax.jit(reference)(values, parameter, concentration)

    gradients = _tail_gradient(implementation, values, (), (parameter, concentration))
    forward = _tail_directional_derivative(implementation, values, (), (parameter, concentration))

    tolerance = 2e-10 if jax.enable_x64.value else 8e-5
    gradient_tolerance = 2e-8 if jax.enable_x64.value else 3e-4
    np.testing.assert_allclose(result, expected, rtol=tolerance, atol=0)
    np.testing.assert_allclose(result, jax_result, rtol=tolerance, atol=0)
    for actual, target in zip(gradients, expected_gradients, strict=True):
        np.testing.assert_allclose(actual, target, rtol=gradient_tolerance, atol=1e-8)
    np.testing.assert_allclose(
        forward, sum(value.sum() for value in expected_gradients), rtol=gradient_tolerance, atol=1e-8
    )
    if input_set == "tail":
        assert np.all(np.isfinite(expected))
        assert np.all(expected < -4)
        assert np.min(expected) < -34
        assert np.all(values > 0)


@pytest.mark.slow
def test_negative_binomial_rng_references_use_gamma_poisson_mixture() -> None:
    key = jax.random.key(0)
    means = jnp.array([0.5, 3.0, 20.0])
    log_means = jnp.log(means)
    concentrations = jnp.array([0.7, 2.5, 10.0])
    gamma_key, poisson_key = jax.random.split(key)
    parameter_dtype = jnp.result_type(means, concentrations)
    unit_rate_draw = jax.random.gamma(
        gamma_key,
        concentrations,
        shape=(4, 3),
        dtype=parameter_dtype,
    )
    expected_mean = jax.random.poisson(
        poisson_key,
        unit_rate_draw * (means / concentrations),
        shape=(4, 3),
        dtype=jnp.int32,
    )
    expected_log_mean = jax.random.poisson(
        poisson_key,
        unit_rate_draw * (jnp.exp(log_means) / concentrations),
        shape=(4, 3),
        dtype=jnp.int32,
    )

    mean_reference = JAX_REFERENCES["negative_binomial"]
    log_mean_reference = JAX_REFERENCES["negative_binomial_log"]
    mean_result = mean_reference.rng(key, means, concentrations, sample_shape=(4,))
    log_mean_result = log_mean_reference.rng(key, log_means, concentrations, sample_shape=(4,))
    compiled_mean_result = jax.jit(partial(mean_reference.rng, sample_shape=(4,)))(
        key,
        means,
        concentrations,
    )
    compiled_log_mean_result = jax.jit(partial(log_mean_reference.rng, sample_shape=(4,)))(
        key,
        log_means,
        concentrations,
    )

    assert mean_result.dtype == jnp.dtype(jnp.int32)
    assert log_mean_result.dtype == jnp.dtype(jnp.int32)
    assert jnp.array_equal(mean_result, expected_mean)
    assert jnp.array_equal(log_mean_result, expected_log_mean)
    assert jnp.array_equal(compiled_mean_result, expected_mean)
    assert jnp.array_equal(compiled_log_mean_result, expected_log_mean)


def test_poisson_log_probability_references_match_public_operations() -> None:
    values = jnp.array([[0], [1], [4], [12]])
    rates = jnp.array([0.2, 1.0, 4.5, 20.0])
    log_rates = jnp.array([-2.0, 0.0, 1.5, 3.0])

    rate_reference = JAX_REFERENCES["poisson"]
    log_rate_reference = JAX_REFERENCES["poisson_log"]

    assert jnp.array_equal(
        rate_reference.elementwise_log_probability(values, rates),
        jax_stats.poisson.logpmf(values, rates),
    )
    assert jnp.allclose(
        log_rate_reference.elementwise_log_probability(values, log_rates),
        jax_stats.poisson.logpmf(values, jnp.exp(log_rates)),
        rtol=3e-6,
        atol=2e-6,
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", ["poisson", "poisson_log"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
@pytest.mark.parametrize("input_set", ["ordinary", "tail"])
@pytest.mark.parametrize("profile_name", ["vector", "likelihood", "channel_prior"])
def test_poisson_benchmark_tails_match_scipy_and_jax(name, operation, input_set, profile_name) -> None:
    profile = PROFILES[profile_name]
    dtype = jnp.asarray(0.0).dtype
    values, parameter = make_tail_arguments(DISTRIBUTIONS_BY_NAME[name], profile, input_set, operation, dtype)
    implementation = getattr(mmmjax, f"{name}_{operation}")
    reference = getattr(JAX_REFERENCES[name], operation)
    assert reference is not None
    assert values.shape == profile.value_shape
    assert parameter.shape == profile.parameter_shape

    parameter64 = np.asarray(parameter, dtype=np.float64)
    rate = np.exp(parameter64) if name == "poisson_log" else parameter64
    counts = np.floor(np.asarray(values, dtype=np.float64))
    expected = getattr(stats.poisson, operation)(counts, rate)

    # Differentiating the Poisson probability sum leaves the mass at the threshold
    # Dividing by the tail probability gives the log-tail derivative
    expected_gradient = np.exp(stats.poisson.logpmf(counts, rate) - expected)
    if operation == "logcdf":
        expected_gradient = -expected_gradient
    if name == "poisson_log":
        expected_gradient *= rate
    expected_gradient = expected_gradient.sum(axis=tuple(range(len(profile.sample_shape))))

    result = jax.jit(implementation)(values, parameter)
    jax_result = jax.jit(reference)(values, parameter)

    (gradient,) = _tail_gradient(implementation, values, (), (parameter,))
    (jax_gradient,) = _tail_gradient(reference, values, (), (parameter,))
    forward = _tail_directional_derivative(implementation, values, (), (parameter,))

    # Native float32 incomplete Gamma values lose a few digits at these larger counts
    value_tolerance = 5e-11 if jax.enable_x64.value else 1e-5
    absolute_tolerance = 1e-14 if jax.enable_x64.value else 1e-7
    np.testing.assert_allclose(result, expected, rtol=value_tolerance, atol=absolute_tolerance)
    _assert_close(result, jax_result)
    tolerance = 2e-11 if jax.enable_x64.value else 3e-5
    np.testing.assert_allclose(gradient, expected_gradient, rtol=tolerance, atol=0)
    np.testing.assert_allclose(gradient, jax_gradient, rtol=tolerance, atol=0)
    np.testing.assert_allclose(forward, expected_gradient.sum(), rtol=tolerance, atol=0)
    if input_set == "tail":
        assert np.all(np.isfinite(expected))
        assert np.all(expected < -4)
        assert np.min(expected) < -33
        assert np.all(values > 0)


def test_poisson_rng_references_match_public_operations() -> None:
    rates = jnp.array([0.2, 2.0, 10.0])
    log_rates = jnp.log(rates)
    key = jax.random.key(0)
    rate_result = JAX_REFERENCES["poisson"].rng(key, rates, sample_shape=(4,))
    log_rate_result = JAX_REFERENCES["poisson_log"].rng(key, log_rates, sample_shape=(4,))
    expected_rate_result = jax.random.poisson(key, rates, shape=(4, 3), dtype=jnp.int32)
    expected_log_rate_result = jax.random.poisson(
        key,
        jnp.exp(log_rates),
        shape=(4, 3),
        dtype=jnp.int32,
    )

    assert rate_result.dtype == jnp.dtype(jnp.int32)
    assert log_rate_result.dtype == jnp.dtype(jnp.int32)
    assert jnp.array_equal(rate_result, expected_rate_result)
    assert jnp.array_equal(log_rate_result, expected_log_rate_result)


@pytest.mark.parametrize("case", _SMOOTH_REFERENCE_CASES, ids=lambda case: case.name)
def test_mmmjax_logpdf_matches_jax_and_scipy(case: _SmoothReferenceCase) -> None:
    reference = JAX_REFERENCES[case.name]
    implementation = getattr(mmmjax, f"{case.name}_logpdf")

    result = implementation(*case.arguments)
    jax_result = reference.elementwise_log_probability(*case.arguments)
    compiled_jax_result = jax.jit(reference.elementwise_log_probability)(*case.arguments)

    _assert_close(result, case.scipy_logpdf)
    _assert_close(result, jax_result)
    _assert_close(result, compiled_jax_result)


@pytest.mark.parametrize("case", _SMOOTH_REFERENCE_CASES, ids=lambda case: case.name)
def test_mmmjax_reverse_mode_matches_jax(case: _SmoothReferenceCase) -> None:
    reference = JAX_REFERENCES[case.name].elementwise_log_probability
    implementation = getattr(mmmjax, f"{case.name}_logpdf")
    argnums = tuple(range(len(case.arguments)))

    result = jax.jit(jax.jacrev(implementation, argnums=argnums))(*case.arguments)
    jax_result = jax.jit(jax.jacrev(reference, argnums=argnums))(*case.arguments)

    for result_jacobian, jax_jacobian in zip(result, jax_result, strict=True):
        _assert_close(result_jacobian, jax_jacobian)


@pytest.mark.parametrize("case", _SMOOTH_REFERENCE_CASES, ids=lambda case: case.name)
def test_mmmjax_forward_mode_matches_jax(case: _SmoothReferenceCase) -> None:
    reference = JAX_REFERENCES[case.name].elementwise_log_probability
    implementation = getattr(mmmjax, f"{case.name}_logpdf")
    argnums = tuple(range(len(case.arguments)))

    result = jax.jit(jax.jacfwd(implementation, argnums=argnums))(*case.arguments)
    jax_result = jax.jit(jax.jacfwd(reference, argnums=argnums))(*case.arguments)

    for result_jacobian, jax_jacobian in zip(result, jax_result, strict=True):
        _assert_close(result_jacobian, jax_jacobian)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_normal_log_probabilities_match_jax_and_scipy(operation: str) -> None:
    values = (
        jnp.array([-40.0, -10.0, -2.0, 0.0, 2.0]) if operation == "logcdf" else jnp.array([-2.0, 0.0, 2.0, 10.0, 40.0])
    )
    location = jnp.asarray(0.4)
    scale = jnp.asarray(1.7)
    implementation = getattr(mmmjax, f"normal_{operation}")
    jax_reference = getattr(JAX_REFERENCES["normal"], operation)
    scipy_reference = getattr(stats.norm, operation)
    assert jax_reference is not None

    result = implementation(values, location, scale)

    _assert_close(result, jax_reference(values, loc=location, scale=scale))
    _assert_scipy_tail_close(
        result,
        scipy_reference(np.asarray(values), loc=float(location), scale=float(scale)),
    )


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_cauchy_log_probabilities_match_jax_and_scipy(operation: str) -> None:
    values = jnp.array([-6.0, -1.0, 0.4, 2.0, 7.0])
    location = jnp.asarray(0.4)
    scale = jnp.asarray(1.7)
    implementation = getattr(mmmjax, f"cauchy_{operation}")
    jax_reference = getattr(JAX_REFERENCES["cauchy"], operation)
    scipy_reference = getattr(stats.cauchy, operation)
    assert jax_reference is not None

    result = implementation(values, location, scale)
    jax_result = jax_reference(values, location, scale)
    scipy_result = scipy_reference(
        np.asarray(values),
        loc=float(location),
        scale=float(scale),
    )

    _assert_close(result, jax_result)
    _assert_scipy_tail_close(result, scipy_result)


@pytest.mark.slow
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_cauchy_benchmark_tails_match_scipy(operation: str) -> None:
    distribution = DISTRIBUTIONS_BY_NAME["cauchy"]
    profile = PROFILES["vector"]
    arguments = make_tail_arguments(
        distribution,
        profile,
        "tail",
        operation,
        jnp.dtype(jnp.float32),
    )
    values, location, scale = arguments
    expected = -jnp.linspace(4.0, 32.0, math.prod(profile.value_shape), dtype=jnp.float32)
    implementation = getattr(mmmjax, f"cauchy_{operation}")
    scipy_reference = getattr(stats.cauchy, operation)

    result = implementation(*arguments)
    scipy_result = scipy_reference(
        np.asarray(values),
        loc=float(location),
        scale=float(scale),
    )

    _assert_close(result, expected)
    _assert_scipy_tail_close(result, scipy_result)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_lognormal_log_probabilities_match_jax_and_scipy(operation: str) -> None:
    values = (
        jnp.array([1e-20, 1e-8, 0.1, 1.0, 10.0]) if operation == "logcdf" else jnp.array([1.0, 10.0, 1e2, 1e8, 1e20])
    )
    location = jnp.asarray(0.4)
    scale = jnp.asarray(0.7)
    implementation = getattr(mmmjax, f"lognormal_{operation}")
    jax_reference = getattr(JAX_REFERENCES["lognormal"], operation)
    scipy_reference = getattr(stats.lognorm, operation)
    assert jax_reference is not None

    result = implementation(values, location, scale)
    jax_result = jax_reference(values, location, scale)
    scipy_result = scipy_reference(
        np.asarray(values),
        float(scale),
        scale=np.exp(float(location)),
    )

    _assert_close(result, jax_result)
    _assert_scipy_tail_close(result, scipy_result)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_exponential_log_probabilities_match_jax_and_scipy(operation: str) -> None:
    values = jnp.array([1e-10, 0.1, 0.5, 1.0])
    rate = jnp.asarray(1.7)
    implementation = getattr(mmmjax, f"exponential_{operation}")
    jax_reference = getattr(JAX_REFERENCES["exponential"], operation)
    scipy_reference = getattr(stats.expon, operation)
    assert jax_reference is not None

    result = implementation(values, rate)
    scipy_result = scipy_reference(np.asarray(values), scale=1 / float(rate))

    _assert_scipy_tail_close(result, scipy_result)
    _assert_close(result, jax_reference(values, rate))


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_half_normal_log_probabilities_match_jax_and_scipy(operation: str) -> None:
    values = (
        jnp.array([1e-10, 1e-5, 0.1, 0.5, 1.0, 2.0])
        if operation == "logcdf"
        else jnp.array([0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
    )
    scale = jnp.asarray(1.7)
    implementation = getattr(mmmjax, f"half_normal_{operation}")
    jax_reference = getattr(JAX_REFERENCES["half_normal"], operation)
    scipy_reference = getattr(stats.halfnorm, operation)
    assert jax_reference is not None

    result = implementation(values, scale)
    jax_result = jax_reference(values, scale)
    scipy_result = scipy_reference(np.asarray(values), scale=float(scale))

    _assert_close(result, jax_result)
    _assert_scipy_tail_close(result, scipy_result)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_inverse_gamma_log_probabilities_match_jax_and_scipy(operation: str) -> None:
    values = (
        jnp.array([0.03, 0.05, 0.1, 0.2, 0.5, 1.0])
        if operation == "logcdf"
        else jnp.array([0.2, 0.5, 1.0, 2.0, 5.0, 20.0])
    )
    shape = jnp.asarray(3.5)
    scale = jnp.asarray(1.2)
    implementation = getattr(mmmjax, f"inverse_gamma_{operation}")
    jax_reference = getattr(JAX_REFERENCES["inverse_gamma"], operation)
    scipy_reference = getattr(stats.invgamma, operation)
    assert jax_reference is not None

    result = implementation(values, shape, scale)
    jax_result = jax_reference(values, shape, scale)
    scipy_result = scipy_reference(np.asarray(values), float(shape), scale=float(scale))

    _assert_close(result, jax_result)
    _assert_scipy_tail_close(result, scipy_result)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_laplace_log_probabilities_match_jax_and_scipy(operation: str) -> None:
    values = jnp.array([-6.0, -1.0, 0.4, 2.0, 7.0])
    location = jnp.asarray(0.4)
    scale = jnp.asarray(1.7)
    implementation = getattr(mmmjax, f"laplace_{operation}")
    jax_reference = getattr(JAX_REFERENCES["laplace"], operation)
    scipy_reference = getattr(stats.laplace, operation)
    assert jax_reference is not None

    result = implementation(values, location, scale)
    jax_result = jax_reference(values, location, scale)
    scipy_result = scipy_reference(
        np.asarray(values),
        loc=float(location),
        scale=float(scale),
    )

    _assert_close(result, jax_result)
    _assert_scipy_tail_close(result, scipy_result)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
@pytest.mark.parametrize("standardized_value", [-1.0, 1.0], ids=["lower", "upper"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_laplace_log_probability_gradients_match_jax(
    operation: str,
    standardized_value: float,
    differentiate,
) -> None:
    location = jnp.asarray(0.4)
    scale = jnp.asarray(1.7)
    value = location + scale * standardized_value
    arguments = (value, location, scale)
    implementation = getattr(mmmjax, f"laplace_{operation}")
    reference = getattr(JAX_REFERENCES["laplace"], operation)
    argnums = (0, 1, 2)
    assert reference is not None

    result = jax.jit(differentiate(implementation, argnums=argnums))(*arguments)
    jax_result = jax.jit(differentiate(reference, argnums=argnums))(*arguments)

    for result_jacobian, jax_jacobian in zip(result, jax_result, strict=True):
        _assert_close(result_jacobian, jax_jacobian)


@pytest.mark.slow
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_laplace_benchmark_tails_match_jax_and_scipy(operation: str) -> None:
    negative_log_probabilities = jnp.array([4.0, 8.0, 16.0, 32.0])
    location = jnp.asarray(0.2)
    scale = jnp.asarray(1.3)
    log_two = jnp.asarray(math.log(2), dtype=negative_log_probabilities.dtype)
    standardized = (
        log_two - negative_log_probabilities if operation == "logcdf" else negative_log_probabilities - log_two
    )
    values = location + scale * standardized
    implementation = getattr(mmmjax, f"laplace_{operation}")
    reference = getattr(JAX_REFERENCES["laplace"], operation)
    scipy_reference = getattr(stats.laplace, operation)
    assert reference is not None

    result = implementation(values, location, scale)
    jax_result = reference(values, location, scale)
    scipy_result = scipy_reference(
        np.asarray(values),
        loc=float(location),
        scale=float(scale),
    )

    def summed(function, current_location, current_scale):
        return jnp.sum(function(values, current_location, current_scale))

    implementation_value, implementation_gradient = jax.value_and_grad(
        partial(summed, implementation),
        argnums=(0, 1),
    )(location, scale)
    jax_value, jax_gradient = jax.value_and_grad(
        partial(summed, reference),
        argnums=(0, 1),
    )(location, scale)

    _assert_close(result, -negative_log_probabilities)
    _assert_close(result, jax_result)
    _assert_scipy_tail_close(result, scipy_result)
    _assert_close(implementation_value, jax_value)
    for result_gradient, jax_gradient_value in zip(implementation_gradient, jax_gradient, strict=True):
        _assert_close(result_gradient, jax_gradient_value)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_uniform_log_probabilities_match_jax_and_scipy(operation: str) -> None:
    values = jnp.array([-1.75, -1.0, 0.5, 2.0, 2.75])
    lower = jnp.asarray(-2.0)
    upper = jnp.asarray(3.0)
    implementation = getattr(mmmjax, f"uniform_{operation}")
    jax_reference = getattr(JAX_REFERENCES["uniform"], operation)
    scipy_reference = getattr(stats.uniform, operation)
    assert jax_reference is not None

    result = implementation(values, lower, upper)
    jax_result = jax_reference(values, lower, upper)
    scipy_result = scipy_reference(
        np.asarray(values),
        loc=float(lower),
        scale=float(upper - lower),
    )

    _assert_close(result, jax_result)
    _assert_close(result, scipy_result)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_uniform_log_probability_gradients_match_jax(operation: str, differentiate) -> None:
    arguments = (jnp.asarray(-0.75), jnp.asarray(-2.0), jnp.asarray(3.0))
    implementation = getattr(mmmjax, f"uniform_{operation}")
    reference = getattr(JAX_REFERENCES["uniform"], operation)
    argnums = (0, 1, 2)
    assert reference is not None

    result = jax.jit(differentiate(implementation, argnums=argnums))(*arguments)
    jax_result = jax.jit(differentiate(reference, argnums=argnums))(*arguments)

    for result_jacobian, jax_jacobian in zip(result, jax_result, strict=True):
        _assert_close(result_jacobian, jax_jacobian)


@pytest.mark.slow
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_uniform_deep_tail_values_and_parameter_gradients_match_jax(operation: str) -> None:
    negative_log_probabilities = jnp.array([4.0, 8.0, 16.0, 32.0])
    tail_probabilities = jnp.exp(-negative_log_probabilities)
    implementation = getattr(mmmjax, f"uniform_{operation}")
    reference = getattr(JAX_REFERENCES["uniform"], operation)
    assert reference is not None

    if operation == "logcdf":
        values, lower, upper = tail_probabilities, jnp.asarray(0.0), jnp.asarray(1.0)
    else:
        values, lower, upper = -tail_probabilities, jnp.asarray(-1.0), jnp.asarray(0.0)

    result = implementation(values, lower, upper)
    jax_result = reference(values, lower, upper)

    def summed(function, current_lower, current_upper):
        return jnp.sum(function(values, current_lower, current_upper))

    implementation_value, implementation_gradient = jax.value_and_grad(
        partial(summed, implementation),
        argnums=(0, 1),
    )(lower, upper)
    jax_value, jax_gradient = jax.value_and_grad(
        partial(summed, reference),
        argnums=(0, 1),
    )(lower, upper)

    _assert_close(result, -negative_log_probabilities)
    _assert_close(result, jax_result)
    _assert_close(implementation_value, jax_value)
    for result_gradient, jax_gradient_value in zip(implementation_gradient, jax_gradient, strict=True):
        _assert_close(result_gradient, jax_gradient_value)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_half_normal_log_probability_gradients_match_jax(operation: str, differentiate) -> None:
    arguments = (jnp.asarray(1.25), jnp.asarray(1.7))
    implementation = getattr(mmmjax, f"half_normal_{operation}")
    reference = getattr(JAX_REFERENCES["half_normal"], operation)
    argnums = (0, 1)
    assert reference is not None

    result = jax.jit(differentiate(implementation, argnums=argnums))(*arguments)
    jax_result = jax.jit(differentiate(reference, argnums=argnums))(*arguments)

    for result_jacobian, jax_jacobian in zip(result, jax_result, strict=True):
        _assert_close(result_jacobian, jax_jacobian)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
@pytest.mark.parametrize("standardized_value", [1.0, 1.25, 4.0], ids=["boundary", "ordinary", "tail"])
def test_mmmjax_half_normal_log_probability_hessian_matches_distribution_identity(
    operation: str,
    standardized_value: float,
) -> None:
    scale = 1.7
    parameters = jnp.array([standardized_value * scale, scale])
    implementation = getattr(mmmjax, f"half_normal_{operation}")

    def implementation_from_array(current):
        return implementation(current[0], current[1])

    probability_function = stats.halfnorm.cdf if operation == "logcdf" else stats.halfnorm.sf
    direction = 1 if operation == "logcdf" else -1
    density_ratio = stats.halfnorm.pdf(standardized_value) / probability_function(standardized_value)
    standardized_gradient = direction * density_ratio
    standardized_curvature = -standardized_value * standardized_gradient - standardized_gradient**2
    expected = (
        np.array(
            [
                [
                    standardized_curvature,
                    -(standardized_gradient + standardized_value * standardized_curvature),
                ],
                [
                    -(standardized_gradient + standardized_value * standardized_curvature),
                    2 * standardized_value * standardized_gradient + standardized_value**2 * standardized_curvature,
                ],
            ]
        )
        / scale**2
    )

    result = jax.jit(jax.hessian(implementation_from_array))(parameters)

    tolerance = 5e-11 if result.dtype == jnp.dtype(jnp.float64) else 3e-5
    np.testing.assert_allclose(result, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("dtype", "standardized_value"),
    [
        pytest.param(jnp.float32, 12.0, id="float32"),
        pytest.param(jnp.float64, 30.0, id="float64"),
    ],
)
def test_mmmjax_half_normal_deep_tail_gradients_match_scipy_mills_ratio(
    dtype,
    standardized_value: float,
) -> None:
    if dtype == jnp.float64 and not jax.enable_x64.value:
        pytest.skip("JAX 64-bit mode is disabled")

    scale = 1.0
    parameters = jnp.array([standardized_value * scale, scale], dtype=dtype)
    inverse_mills = math.sqrt(2 / math.pi) / special.erfcx(standardized_value / math.sqrt(2))
    expected = jnp.array(
        [-inverse_mills / scale, standardized_value * inverse_mills / scale],
        dtype=dtype,
    )

    def logsf_from_array(current):
        return mmmjax.half_normal_logsf(current[0], current[1])

    forward = jax.jacfwd(logsf_from_array)(parameters)
    reverse = jax.jacrev(logsf_from_array)(parameters)

    tolerance = 5e-10 if dtype == jnp.float64 else 5e-6
    np.testing.assert_allclose(forward, expected, rtol=tolerance, atol=0)
    np.testing.assert_allclose(reverse, expected, rtol=tolerance, atol=0)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_normal_log_probability_gradients_match_jax(operation: str, differentiate) -> None:
    arguments = (jnp.asarray(1.25), jnp.asarray(-0.3), jnp.asarray(1.7))
    implementation = getattr(mmmjax, f"normal_{operation}")
    reference = getattr(jax_stats.norm, operation)
    argnums = (0, 1, 2)

    result = jax.jit(differentiate(implementation, argnums=argnums))(*arguments)
    jax_result = jax.jit(differentiate(reference, argnums=argnums))(*arguments)

    for result_jacobian, jax_jacobian in zip(result, jax_result, strict=True):
        _assert_close(result_jacobian, jax_jacobian)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_lognormal_log_probability_gradients_match_jax_transform(operation: str, differentiate) -> None:
    arguments = (jnp.asarray(1.25), jnp.asarray(-0.3), jnp.asarray(1.7))
    implementation = getattr(mmmjax, f"lognormal_{operation}")
    normal_reference = getattr(jax_stats.norm, operation)
    argnums = (0, 1, 2)

    def reference(value, location, scale):
        return normal_reference(jnp.log(value), loc=location, scale=scale)

    result = jax.jit(differentiate(implementation, argnums=argnums))(*arguments)
    jax_result = jax.jit(differentiate(reference, argnums=argnums))(*arguments)

    for result_jacobian, jax_jacobian in zip(result, jax_result, strict=True):
        _assert_close(result_jacobian, jax_jacobian)


@pytest.mark.parametrize("distribution", ["normal", "lognormal"])
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_log_probability_second_derivatives_match_jax(distribution: str, operation: str) -> None:
    parameters = jnp.array([1.25, -0.3, 1.7])
    implementation = getattr(mmmjax, f"{distribution}_{operation}")
    normal_reference = getattr(jax_stats.norm, operation)

    def implementation_from_array(current):
        return implementation(current[0], current[1], current[2])

    def reference_from_array(current):
        value = jnp.log(current[0]) if distribution == "lognormal" else current[0]
        return normal_reference(value, loc=current[1], scale=current[2])

    result = jax.jit(jax.hessian(implementation_from_array))(parameters)
    jax_result = jax.jit(jax.hessian(reference_from_array))(parameters)

    _assert_close(result, jax_result)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("dtype", "magnitude", "scale"),
    [
        pytest.param(jnp.float32, 20.0, 1.0, id="float32"),
        pytest.param(jnp.float64, 100.0, 1.0, id="float64"),
    ],
)
@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_normal_deep_tail_gradients_match_scipy_mills_ratio(
    dtype,
    magnitude: float,
    scale: float,
    operation: str,
) -> None:
    if dtype == jnp.float64 and not jax.enable_x64.value:
        pytest.skip("JAX 64-bit mode is disabled")

    direction = 1 if operation == "logcdf" else -1
    arguments = jnp.array([direction * -magnitude, 0.0, scale], dtype=dtype)
    standardized_magnitude = magnitude / scale
    inverse_mills = math.sqrt(2 / math.pi) / special.erfcx(standardized_magnitude / math.sqrt(2))
    expected = jnp.array(
        [
            direction * inverse_mills / scale,
            -direction * inverse_mills / scale,
            inverse_mills * standardized_magnitude / scale,
        ],
        dtype=dtype,
    )
    implementation = getattr(mmmjax, f"normal_{operation}")

    forward = jax.jacfwd(lambda current: implementation(current[0], current[1], current[2]))(arguments)
    reverse = jax.jacrev(lambda current: implementation(current[0], current[1], current[2]))(arguments)

    _assert_scipy_tail_close(forward, expected)
    _assert_scipy_tail_close(reverse, expected)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_normal_curvature_matches_scipy_mills_ratio(operation: str) -> None:
    direction = 1 if operation == "logcdf" else -1
    value = direction * -2.0
    scale = 1.0
    standardized_magnitude = abs(value) / scale
    inverse_mills = math.sqrt(2 / math.pi) / special.erfcx(standardized_magnitude / math.sqrt(2))
    expected = -inverse_mills * (inverse_mills - standardized_magnitude) / scale**2
    implementation = getattr(mmmjax, f"normal_{operation}")

    result = jax.grad(jax.grad(lambda current: implementation(current, 0.0, scale)))(value)

    np.testing.assert_allclose(result, expected, rtol=3e-5, atol=0)


@pytest.mark.parametrize("operation", ["logcdf", "logsf"])
def test_mmmjax_lognormal_deep_tail_gradients_match_scipy_mills_ratio(operation: str) -> None:
    direction = 1 if operation == "logcdf" else -1
    location = direction * 20.0
    scale = 1.0
    arguments = jnp.array([1.0, location, scale], dtype=jnp.float32)
    standardized_magnitude = abs(location) / scale
    inverse_mills = math.sqrt(2 / math.pi) / special.erfcx(standardized_magnitude / math.sqrt(2))
    expected = jnp.array(
        [
            direction * inverse_mills / scale,
            -direction * inverse_mills / scale,
            inverse_mills * standardized_magnitude / scale,
        ],
        dtype=jnp.float32,
    )
    implementation = getattr(mmmjax, f"lognormal_{operation}")

    forward = jax.jacfwd(lambda current: implementation(current[0], current[1], current[2]))(arguments)
    reverse = jax.jacrev(lambda current: implementation(current[0], current[1], current[2]))(arguments)

    _assert_scipy_tail_close(forward, expected)
    _assert_scipy_tail_close(reverse, expected)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        pytest.param(
            "beta",
            (jnp.full((2, 1), 2.5), jnp.full((3,), 3.5)),
            id="beta",
        ),
        pytest.param(
            "cauchy",
            (jnp.full((2, 1), 0.2), jnp.full((3,), 1.3)),
            id="cauchy",
        ),
        pytest.param("exponential", (jnp.full((2, 3), 1.3),), id="exponential"),
        pytest.param(
            "gamma",
            (jnp.full((2, 1), 2.5), jnp.full((3,), 1.3)),
            id="gamma",
        ),
        pytest.param("half_normal", (jnp.full((2, 3), 1.3),), id="half-normal"),
        pytest.param(
            "inverse_gamma",
            (jnp.full((2, 1), 3.5), jnp.full((3,), 1.2)),
            id="inverse-gamma",
        ),
        pytest.param(
            "laplace",
            (jnp.full((2, 1), 0.2), jnp.full((3,), 1.3)),
            id="laplace",
        ),
        pytest.param(
            "lognormal",
            (jnp.full((2, 1), 0.2), jnp.full((3,), 0.8)),
            id="lognormal",
        ),
        pytest.param(
            "normal",
            (jnp.full((2, 1), 0.2), jnp.full((3,), 1.3)),
            id="normal",
        ),
        pytest.param(
            "student_t",
            (
                jnp.full((2, 1), 5.0),
                jnp.full((3,), 0.2),
                jnp.asarray(1.3),
            ),
            id="student-t",
        ),
        pytest.param(
            "uniform",
            (jnp.full((2, 1), -1.0), jnp.full((3,), 1.0)),
            id="uniform",
        ),
    ],
)
def test_mmmjax_rng_matches_jax_benchmark_contract(
    name: str,
    parameters: tuple[jax.Array, ...],
) -> None:
    reference = JAX_REFERENCES[name]
    implementation = getattr(mmmjax, f"{name}_rng")
    compiled_reference = jax.jit(partial(reference.rng, sample_shape=(4,)))

    result = implementation(jax.random.key(0), *parameters, sample_shape=(4,))
    jax_result = reference.rng(jax.random.key(0), *parameters, sample_shape=(4,))
    compiled_jax_result = compiled_reference(jax.random.key(0), *parameters)

    expected_dtype = jnp.result_type(*parameters)
    assert result.shape == (4, 2, 3)
    assert result.dtype == expected_dtype
    assert jnp.all(jnp.isfinite(result))
    assert jax_result.shape == result.shape
    assert jax_result.dtype == result.dtype
    assert jnp.all(jnp.isfinite(jax_result))
    assert compiled_jax_result.shape == result.shape
    assert compiled_jax_result.dtype == result.dtype
    assert jnp.all(jnp.isfinite(compiled_jax_result))


@jax.jit(static_argnames="function")
def _tail_gradient(function, values, fixed_parameters, parameters):
    # Keeping data dynamic lets ordinary and tail cases reuse the compiled derivative
    def summed(parameters):
        return jnp.sum(function(values, *fixed_parameters, *parameters))

    return jax.grad(summed)(parameters)


@jax.jit(static_argnames="function")
def _tail_directional_derivative(function, values, fixed_parameters, parameters):
    def summed(parameters):
        return jnp.sum(function(values, *fixed_parameters, *parameters))

    tangents = jax.tree.map(jnp.ones_like, parameters)
    return jax.jvp(summed, (parameters,), (tangents,))[1]


def _assert_close(actual, expected) -> None:
    actual_array = jnp.asarray(actual)
    tolerance = 1e-12 if actual_array.dtype == jnp.dtype(jnp.float64) else 3e-6
    np.testing.assert_allclose(actual_array, expected, rtol=tolerance, atol=tolerance)


def _assert_scipy_tail_close(actual, expected) -> None:
    actual_array = jnp.asarray(actual)
    tolerance = 5e-11 if actual_array.dtype == jnp.dtype(jnp.float64) else 3e-6
    np.testing.assert_allclose(actual_array, expected, rtol=tolerance, atol=0)
