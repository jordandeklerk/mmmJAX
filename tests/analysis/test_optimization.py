"""Tests for fixed-budget allocation with posterior response uncertainty."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest
import xarray as xr
from scipy.optimize import OptimizeResult

import mmmjax
import mmmjax.analysis.optimization as optimization
from mmmjax import (
    Data,
    Interval,
    Model,
    Positive,
    Real,
    SpendConstraint,
    fit_data_scaling,
    geometric_adstock,
    hill_saturation,
    media_metrics,
    optimize_budget,
    prepare_data,
    root_saturation,
)
from mmmjax.data._results import _collect_results


def _problem(*, spend_unit=1.0, transformed=None):
    reference = np.array([6.0, 9.0, 5.0])
    exposure = np.array([0.4, 0.6])[:, None] * reference
    frame = pl.DataFrame(
        {
            "week": [1, 2],
            "video": exposure[:, 0],
            "search": exposure[:, 1],
            "email": exposure[:, 2],
            "video_cost": exposure[:, 0] * spend_unit,
            "search_cost": exposure[:, 1] * spend_unit,
            "email_cost": exposure[:, 2] * spend_unit,
        }
    )
    data = prepare_data(
        frame,
        time="week",
        media=["video", "search", "email"],
        spend=["video_cost", "search_cost", "email_cost"],
    )
    curvature = np.array([[2.0, 0.6, 0.2], [0.6, 1.5, 0.3], [0.2, 0.3, 1.0]])

    def quadratic(media, coefficient):
        difference = media.sum(axis=0) - coefficient**2
        response = 1000.0 - 0.5 * difference @ jnp.asarray(curvature) @ difference
        return {"expected": jnp.full(media.shape[0], response / media.shape[0])}

    def density(expected):
        raise AssertionError("Budget allocation must not evaluate the log density")

    def generated(key, expected):
        raise AssertionError("Budget allocation must not generate observations")

    model = Model(
        parameters={"coefficient": Real((3,))},
        log_density=density,
        generated_quantities=generated,
        data=data,
        transformed_parameters=quadratic if transformed is None else transformed,
        dims={"coefficient": ("channel",)},
    )
    coefficients = np.array(
        [[[3.0, 4.0, 2.0], [2.0, 3.0, 3.0]], [[4.0, 2.0, 3.0], [3.0, 3.0, 2.0]]],
        dtype=np.float32,
    )
    results = _collect_results(
        {"coefficient": coefficients},
        data=data,
        dims={"coefficient": ("channel",)},
        coords={"chain": [3, 9], "draw": [10, 30]},
    )
    return model, results, curvature


def _optimize(model, results, **kwargs):
    options = {
        "budget": 20.0,
        "quantity": "expected",
        "spend_to_media": "proportional",
        "bounds": (0.0, 40.0),
    }
    options.update(kwargs)
    return optimize_budget(model, results, **options)


def _response(results, curvature, allocation):
    difference = np.asarray(allocation) - results["posterior"]["coefficient"].values.astype(float) ** 2
    return 1000.0 - 0.5 * np.einsum("...i,ij,...j->...", difference, curvature, difference)


def _uncertain_linear_problem():
    frame = pl.DataFrame({"week": [1], "video": [0.5], "search": [0.5]})
    data = prepare_data(frame, time="week", media=["video", "search"], spend=["video", "search"])

    def transformed(media, gain):
        return {"expected": 10.0 + gain * (0.2 + media[..., 0])}

    model = Model(
        parameters={"gain": Real()},
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=transformed,
    )
    results = _collect_results({"gain": np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)}, data=data)
    return model, results


def _root_response_problem(weights):
    frame = pl.DataFrame({"week": [1], "video": [0.5], "search": [0.5]})
    data = prepare_data(frame, time="week", media=["video", "search"], spend=["video", "search"])
    model = Model(
        parameters={"weight": Real((2,))},
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=lambda media, weight: {"expected": jnp.sqrt(media) @ weight},
        dims={"weight": ("channel",)},
    )
    results = _collect_results(
        {"weight": np.array([[weights]], dtype=np.float32)}, data=data, dims={"weight": ("channel",)}
    )
    return model, results


def _mixed_reach_frequency_problem(*, zero_spend_channels=()):
    portions = np.array([0.4, 0.6])
    data = prepare_data(
        pl.DataFrame(
            {
                "week": [1, 2],
                "search": 6.0 * portions,
                "search_cost": 6.0 * portions,
                "video_reach": 4.5 * portions,
                "video_frequency": [2.0, 2.0],
                "video_cost": 9.0 * portions,
                "audio_reach": 1.25 * portions,
                "audio_frequency": [4.0, 4.0],
                "audio_cost": 5.0 * portions,
            }
        ),
        time="week",
        media=["search"],
        spend=["search_cost"],
        reach=["video_reach", "audio_reach"],
        media_frequency=["video_frequency", "audio_frequency"],
        rf_spend=["video_cost", "audio_cost"],
        rf_channels=["video", "audio"],
    )
    for channel in zero_spend_channels:
        role, index = {"search": ("spend", 0), "video": ("rf_spend", 0), "audio": ("rf_spend", 1)}[channel]
        data.arrays[role][..., index] = 0.0
    curvature = np.array([[2.0, 0.6, 0.2], [0.6, 1.5, 0.3], [0.2, 0.3, 1.0]])

    def transformed(media, reach, media_frequency, coefficient):
        exposure = jnp.concatenate((media, reach * media_frequency), axis=-1).sum(axis=0)
        difference = exposure - coefficient**2
        response = 1000.0 - 0.5 * difference @ jnp.asarray(curvature) @ difference
        return {"expected": jnp.full(media.shape[0], response / media.shape[0])}

    dims = {"coefficient": ("effect",)}
    labels = ["search", "video", "audio"]
    model = Model(
        parameters={"coefficient": Real((3,))},
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=transformed,
        dims=dims,
        coords={"effect": labels},
    )
    coefficients = np.array(
        [[[3.0, 4.0, 2.0], [2.0, 3.0, 3.0]], [[4.0, 2.0, 3.0], [3.0, 3.0, 2.0]]],
        dtype=np.float32,
    )
    results = _collect_results(
        {"coefficient": coefficients},
        data=data,
        dims=dims,
        coords={"chain": [3, 9], "draw": [10, 30], "effect": labels},
    )
    return model, results, curvature


@pytest.mark.parametrize("batch_size", [1, 3])
def test_optimize_budget_applies_custom_utility_to_absolute_response_draws(batch_size):
    model, results = _uncertain_linear_problem()

    def utility(response):
        assert response.shape == (2, 2)
        return jnp.mean(response) - jnp.var(response)

    allocation = optimize_budget(model, results, quantity="expected", utility_function=utility, batch_size=batch_size)
    mean_allocation = optimize_budget(model, results, quantity="expected", batch_size=batch_size)

    # For R = 10 + gain * (0.2 + x), mean(R) - var(R) is a concave
    # quadratic. Correlation between baseline and gain shifts its optimum.
    gain = np.arange(4.0).reshape(2, 2)
    expected_video = gain.mean() / (2.0 * gain.var()) - 0.2
    np.testing.assert_allclose(
        allocation["spend"].sel(allocation="optimized"), [expected_video, 1.0 - expected_video], atol=3e-4
    )
    np.testing.assert_allclose(mean_allocation["spend"].sel(allocation="optimized"), [1.0, 0.0], atol=2e-5)

    assert allocation["utility"].dims == ("allocation",)
    assert allocation.attrs["objective"] == "custom utility"
    assert mean_allocation.attrs["objective"] == "posterior mean response"

    response = 10.0 + gain[..., None] * (0.2 + np.array([0.5, expected_video]))
    expected_utility = response.mean(axis=(0, 1)) - response.var(axis=(0, 1))
    np.testing.assert_allclose(allocation["response"], response, atol=1e-4)
    np.testing.assert_allclose(allocation["utility"], expected_utility, atol=2e-5)
    np.testing.assert_allclose(mean_allocation["utility"], mean_allocation["response"].mean(("chain", "draw")))
    assert allocation["utility"].sel(allocation="optimized") > allocation["utility"].sel(allocation="reference")

    # Scoring changes instead would remove the uncertain baseline and favor
    # spending the entire budget on video, which is a different objective.
    difference_optimum = min(1.0, 0.5 + gain.mean() / (2.0 * gain.var()))
    assert not np.isclose(expected_video, difference_optimum)


def test_optimize_budget_custom_mean_matches_default_objective():
    model, results, _ = _problem()
    default = _optimize(model, results)
    explicit = _optimize(model, results, utility_function=jnp.mean)

    np.testing.assert_allclose(explicit["spend"], default["spend"], atol=4e-4)
    np.testing.assert_allclose(explicit["response"], default["response"], atol=0.01)
    np.testing.assert_allclose(explicit["utility"], explicit["response"].mean(("chain", "draw")), atol=1e-4)


@pytest.mark.parametrize("utility_function", ["mean", 1.0, False])
def test_optimize_budget_rejects_noncallable_utility(utility_function):
    model, results, _ = _problem()

    with pytest.raises(ValueError, match="utility_function"):
        _optimize(model, results, utility_function=utility_function)


@pytest.mark.parametrize("fixed", [False, True], ids=["free", "fixed"])
@pytest.mark.parametrize(
    "value",
    [np.array([1.0]), 1, True, 1.0 + 0.0j, np.nan, np.inf, -np.inf],
    ids=["vector", "integer", "boolean", "complex", "nan", "positive_infinity", "negative_infinity"],
)
def test_optimize_budget_rejects_invalid_utility_outputs(value, fixed):
    model, results, _ = _problem()
    bounds = {"video": (6.0, 6.0), "search": (9.0, 9.0), "email": (5.0, 5.0)} if fixed else (0.0, 20.0)

    with pytest.raises((TypeError, ValueError), match="utility"):
        _optimize(model, results, bounds=bounds, utility_function=lambda response: jnp.asarray(value))


def test_optimize_budget_reports_custom_utility_for_a_unique_allocation():
    model, results = _uncertain_linear_problem()
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        bounds={"video": (0.4, 0.4), "search": (0.6, 0.6)},
        utility_function=lambda response: jnp.mean(response) - jnp.var(response),
    )

    np.testing.assert_allclose(allocation["utility"], [10.4375, 10.45], atol=2e-5)
    assert allocation.attrs["iterations"] == 0
    assert allocation.attrs["function_evaluations"] == 0


def test_optimize_budget_rejects_nonfinite_custom_utility_gradients():
    model, results = _uncertain_linear_problem()

    def utility(response):
        mean = jnp.mean(response)
        return jnp.sqrt(mean - jax.lax.stop_gradient(mean))

    with pytest.raises(ValueError, match="gradient"):
        optimize_budget(model, results, quantity="expected", utility_function=utility)


def test_optimize_budget_rejects_nonfinite_responses_hidden_by_custom_utility():
    def transformed(media, coefficient):
        response = jnp.where(coefficient[0] == 3.0, jnp.nan, media.sum())
        return {"expected": jnp.full(media.shape[0], response)}

    model, results, _ = _problem(transformed=transformed)

    with pytest.raises(ValueError):
        _optimize(model, results, utility_function=jnp.nanmean)


@pytest.mark.slow
def test_optimize_budget_defaults_to_reference_total_and_proportional_media():
    model, results, _ = _problem()
    allocation = optimize_budget(model, results, quantity="expected")
    explicit_none = optimize_budget(
        model,
        results,
        quantity="expected",
        budget=None,
        bounds=None,
        spend_constraint_lower=None,
        spend_constraint_upper=None,
    )
    explicit = _optimize(model, results, budget=20.0, bounds=(0.0, 20.0))

    xr.testing.assert_identical(allocation, explicit)
    xr.testing.assert_identical(explicit_none, explicit)
    np.testing.assert_array_equal(allocation["lower_bound"], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(allocation["upper_bound"], [20.0, 20.0, 20.0])


def test_optimize_budget_uses_overridden_total_for_default_bounds():
    model, results, _ = _problem()
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        budget=35.0,
        channels=["search", "video"],
        spend_periods=[2],
    )

    np.testing.assert_array_equal(allocation.channel, ["search", "video"])
    np.testing.assert_array_equal(allocation["lower_bound"], [0.0, 0.0])
    np.testing.assert_array_equal(allocation["upper_bound"], [35.0, 35.0])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized").sum(), 35.0, rtol=2e-6)
    assert allocation.attrs["budget"] == 35.0
    assert allocation.attrs["reference_budget"] == pytest.approx(9.0)


@pytest.mark.parametrize("use_new_data", [False, True])
def test_optimize_budget_infers_total_only_from_selected_channels_and_spending_periods(use_new_data):
    model, results, _ = _problem()
    frame = pl.DataFrame(
        {
            "week": [1, 2],
            "video": [4.0, 8.0],
            "search": [10.0, 20.0],
            "email": [6.0, 12.0],
            "video_cost": [2.0, 4.0],
            "search_cost": [5.0, 10.0],
            "email_cost": [3.0, 6.0],
        }
    )
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        channels=["search", "video"],
        spend_periods=[2],
        response_periods=[1, 2],
        new_data=frame if use_new_data else None,
    )
    expected = 14.0 if use_new_data else 9.0
    assert allocation.attrs["budget"] == pytest.approx(expected)
    assert allocation.attrs["reference_budget"] == allocation.attrs["budget"]
    np.testing.assert_allclose(allocation["spend"].sum("channel"), expected, rtol=2e-6)
    np.testing.assert_allclose(allocation["initial_spend"].sum(), expected, rtol=2e-6)
    np.testing.assert_array_equal(allocation["lower_bound"], [0.0, 0.0])
    np.testing.assert_allclose(allocation["upper_bound"], [expected, expected], rtol=2e-6)


def test_optimize_budget_does_not_adjust_inferred_total_to_infeasible_bounds():
    model, results, _ = _problem()
    with pytest.raises(ValueError, match="budget must lie between"):
        _optimize(model, results, budget=None, bounds=(0.0, 2.0))


@pytest.mark.parametrize("budget", [20.0, 35.0])
@pytest.mark.parametrize("spend_unit", [1.0, 1_000_000.0])
def test_optimize_budget_maximizes_joint_posterior_response(budget, spend_unit):
    model, results, curvature = _problem(spend_unit=spend_unit)
    original_results = results.copy(deep=True)
    original_inputs = {name: np.asarray(value).copy() for name, value in model.data.values.items()}

    allocation = _optimize(model, results, budget=budget * spend_unit, bounds=(0.0, 40.0 * spend_unit))

    target = (results["posterior"]["coefficient"].values.astype(float) ** 2).mean(axis=(0, 1))
    direction = np.linalg.solve(curvature, np.ones(3))
    expected = target - direction * (target.sum() - budget) / direction.sum()
    optimized = allocation["spend"].sel(allocation="optimized").values / spend_unit
    np.testing.assert_allclose(optimized, expected, rtol=3e-4, atol=3e-4)
    np.testing.assert_allclose(optimized.sum(), budget, rtol=2e-6)
    np.testing.assert_allclose(allocation["spend"].sel(allocation="reference"), np.array([6, 9, 5]) * spend_unit)

    assert "optimize_budget" in mmmjax.__all__
    assert allocation["spend"].dims == ("allocation", "channel")
    assert allocation["response"].dims == ("chain", "draw", "allocation")
    assert allocation["response_change"].dims == ("chain", "draw")
    assert allocation["initial_spend"].dims == ("channel",)
    np.testing.assert_array_equal(allocation.allocation, ["reference", "optimized"])
    np.testing.assert_array_equal(allocation.channel, ["video", "search", "email"])
    np.testing.assert_array_equal(allocation.chain, [3, 9])
    np.testing.assert_array_equal(allocation.draw, [10, 30])
    np.testing.assert_array_equal(allocation.spend_period, [1, 2])
    np.testing.assert_array_equal(allocation.response_period, [1, 2])
    reference_response = _response(results, curvature, [6, 9, 5])
    optimized_response = _response(results, curvature, optimized)
    np.testing.assert_allclose(allocation["response"].sel(allocation="reference"), reference_response, atol=1e-4)
    np.testing.assert_allclose(allocation["response"].sel(allocation="optimized"), optimized_response, atol=1e-4)
    np.testing.assert_allclose(allocation["response_change"], optimized_response - reference_response, atol=2e-4)
    assert allocation.attrs["budget"] == budget * spend_unit
    assert allocation.attrs["reference_budget"] == pytest.approx(20.0 * spend_unit)
    assert allocation.attrs["solver"] == "SLSQP"
    assert allocation.attrs["success"]
    assert isinstance(allocation.attrs["iterations"], int)
    xr.testing.assert_identical(results, original_results)
    for name, original in original_inputs.items():
        np.testing.assert_array_equal(model.data.values[name], original)


def test_optimize_budget_enforces_channel_bounds():
    model, results, _ = _problem()
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        bounds={"email": (0.0, 20.0), "video": (10.0, 12.0), "search": (0.0, 6.0)},
    )
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), [10.0, 6.0, 4.0], atol=2e-4)
    np.testing.assert_array_equal(allocation["lower_bound"], [10, 0, 0])
    np.testing.assert_array_equal(allocation["upper_bound"], [12, 6, 20])
    initial = allocation["initial_spend"].values
    np.testing.assert_allclose(initial.sum(), 20.0)
    assert np.all(initial >= allocation["lower_bound"].values)
    assert np.all(initial <= allocation["upper_bound"].values)


def test_optimize_budget_preserves_total_with_fifty_percent_reference_bounds():
    model, results, _ = _problem(spend_unit=1_000.0)
    reference = {"video": 6_000.0, "search": 9_000.0, "email": 5_000.0}
    bounds = {channel: (0.5 * spend, 1.5 * spend) for channel, spend in reference.items()}

    allocation = optimize_budget(model, results, quantity="expected", bounds=bounds)
    relative = optimize_budget(
        model,
        results,
        quantity="expected",
        spend_constraint_lower=0.5,
        spend_constraint_upper=0.5,
    )

    xr.testing.assert_identical(relative, allocation)
    np.testing.assert_array_equal(allocation["lower_bound"], [3_000.0, 4_500.0, 2_500.0])
    np.testing.assert_array_equal(allocation["upper_bound"], [9_000.0, 13_500.0, 7_500.0])
    optimized = allocation["spend"].sel(allocation="optimized").values
    np.testing.assert_allclose(optimized.sum(), sum(reference.values()), rtol=2e-6)
    assert np.all(optimized >= allocation["lower_bound"].values)
    assert np.all(optimized <= allocation["upper_bound"].values)
    assert allocation.attrs["budget"] == pytest.approx(allocation.attrs["reference_budget"])
    assert float(allocation["response_change"].mean()) > 0


def test_optimize_budget_applies_asymmetric_constraint_vectors_in_channel_order():
    model, results, _ = _problem()
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        spend_constraint_lower=[0.0, 0.5, 1.0],
        spend_constraint_upper=[1.0, 0.0, 3.0],
    )

    np.testing.assert_array_equal(allocation.channel, ["video", "search", "email"])
    np.testing.assert_array_equal(allocation["lower_bound"], [6.0, 4.5, 0.0])
    np.testing.assert_array_equal(allocation["upper_bound"], [12.0, 9.0, 20.0])
    optimized = allocation["spend"].sel(allocation="optimized").values
    np.testing.assert_allclose(optimized.sum(), 20.0, rtol=2e-6)
    assert np.all(optimized >= allocation["lower_bound"].values)
    assert np.all(optimized <= allocation["upper_bound"].values)


@pytest.mark.parametrize("use_new_data", [False, True])
def test_optimize_budget_centers_relative_bounds_on_selected_reference_shares(use_new_data):
    model, results, _ = _problem()
    frame = pl.DataFrame(
        {
            "week": [1, 2],
            "video": [4.0, 8.0],
            "search": [4.0, 20.0],
            "email": [6.0, 12.0],
            "video_cost": [2.0, 4.0],
            "search_cost": [2.0, 10.0],
            "email_cost": [3.0, 6.0],
        }
    )
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        budget=35.0,
        channels=["search", "video"],
        spend_periods=[2],
        response_periods=[1, 2],
        new_data=frame if use_new_data else None,
        spend_constraint_lower=[0.2, 0.6],
        spend_constraint_upper=[0.1, 0.8],
    )

    reference = np.array([10.0, 4.0] if use_new_data else [5.4, 3.6])
    center = 35.0 * reference / reference.sum()
    np.testing.assert_array_equal(allocation.channel, ["search", "video"])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="reference"), reference)
    np.testing.assert_allclose(allocation["lower_bound"], [0.8, 0.4] * center)
    np.testing.assert_allclose(allocation["upper_bound"], [1.1, 1.8] * center)
    np.testing.assert_allclose(allocation["initial_spend"], center)
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized").sum(), 35.0, rtol=2e-6)
    assert allocation.attrs["reference_budget"] == pytest.approx(reference.sum())


@pytest.mark.parametrize(
    ("constraints", "lower", "upper"),
    [
        ({"spend_constraint_lower": 0.5}, [3.0, 4.5, 2.5], [20.0, 20.0, 20.0]),
        ({"spend_constraint_upper": 1.5}, [0.0, 0.0, 0.0], [15.0, 22.5, 12.5]),
    ],
)
def test_optimize_budget_retains_default_bound_on_unspecified_constraint_side(constraints, lower, upper):
    model, results, _ = _problem()
    allocation = optimize_budget(model, results, quantity="expected", **constraints)

    np.testing.assert_array_equal(allocation["lower_bound"], lower)
    np.testing.assert_array_equal(allocation["upper_bound"], upper)
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized").sum(), 20.0, rtol=2e-6)


@pytest.mark.parametrize("budget", [None, 35.0])
def test_optimize_budget_zero_relative_constraints_fix_reference_shares(monkeypatch, budget):
    model, results, _ = _problem()

    def unexpected_solver(*args, **kwargs):
        raise AssertionError("Zero relative constraints determine the allocation")

    monkeypatch.setattr(optimization, "minimize", unexpected_solver)
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        budget=budget,
        spend_constraint_lower=0.0,
        spend_constraint_upper=0.0,
    )

    center = np.array([6.0, 9.0, 5.0]) * ((20.0 if budget is None else budget) / 20.0)
    np.testing.assert_allclose(allocation["lower_bound"], center)
    np.testing.assert_allclose(allocation["upper_bound"], center)
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), center)
    assert allocation.attrs["iterations"] == 0


def test_optimize_budget_preserves_selection_order_and_fixed_channels():
    model, results, curvature = _problem()
    allocation = _optimize(
        model,
        results,
        budget=15.0,
        channels=["search", "video"],
        bounds={"video": (0.0, 15.0), "search": (0.0, 15.0)},
        initial_spend={"video": 10.0, "search": 5.0},
        batch_size=3,
    )
    np.testing.assert_array_equal(allocation.channel, ["search", "video"])
    np.testing.assert_array_equal(allocation["initial_spend"], [5.0, 10.0])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), [7.13043478, 7.86956522], atol=2e-3)
    optimized = allocation["spend"].sel(allocation="optimized").values
    expected = _response(results, curvature, [optimized[1], optimized[0], 5.0])
    np.testing.assert_allclose(allocation["response"].sel(allocation="optimized"), expected, atol=1e-4)
    assert allocation.attrs["reference_budget"] == pytest.approx(15.0)


@pytest.mark.parametrize("conversion", [None, "reach", "frequency"], ids=["default", "reach", "frequency"])
def test_optimize_budget_rf_only_distinguishes_reach_and_frequency_response(conversion):
    data = prepare_data(
        pl.DataFrame(
            {
                "week": [1],
                "video_reach": [2.0],
                "audio_reach": [3.0],
                "video_frequency": [2.0],
                "audio_frequency": [1.0],
                "video_cost": [4.0],
                "audio_cost": [3.0],
            }
        ),
        time="week",
        reach=["video_reach", "audio_reach"],
        media_frequency=["video_frequency", "audio_frequency"],
        rf_spend=["video_cost", "audio_cost"],
        rf_channels=["video", "audio"],
    )

    def transformed(reach, media_frequency, gain):
        return {"expected": (reach * jnp.log1p(media_frequency)) @ gain}

    model = Model(
        parameters={"gain": Positive(dims="rf_channel")},
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=transformed,
    )
    gains = np.array([[[2.0, 1.0], [4.0, 2.0]]], dtype=np.float32)
    results = _collect_results({"gain": gains}, data=data, dims={"gain": ("rf_channel",)})
    options = {} if conversion is None else {"spend_to_rf": conversion}
    allocation = optimize_budget(model, results, quantity="expected", tolerance=1e-7, **options)

    # Scaling reach gives linear returns; scaling frequency saturates and has
    # the interior solution 4 / (2 + video) = 3 / (10 - video).
    expected = np.array([34.0 / 7, 15.0 / 7] if conversion == "frequency" else [7.0, 0.0])
    optimized = allocation["spend"].sel(allocation="optimized").values
    np.testing.assert_allclose(optimized, expected, atol=2e-4)
    np.testing.assert_array_equal(allocation.channel, ["video", "audio"])
    np.testing.assert_array_equal(allocation.channel_type, ["reach_frequency", "reach_frequency"])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="reference"), [4.0, 3.0])
    assert allocation.attrs["budget"] == pytest.approx(7.0)
    for label, spend in [("reference", np.array([4.0, 3.0])), ("optimized", optimized)]:
        if conversion == "frequency":
            effect = np.array([2.0, 3.0]) * np.log1p(spend / [2.0, 3.0])
        else:
            effect = spend / [2.0, 1.0] * np.log1p([2.0, 1.0])
        np.testing.assert_allclose(allocation["response"].sel(allocation=label), gains @ effect, atol=2e-5)


@pytest.mark.parametrize("conversion", ["reach", "frequency"])
def test_optimize_budget_mixed_media_and_rf_maximizes_joint_posterior_response(conversion):
    model, results, curvature = _mixed_reach_frequency_problem()
    original_inputs = {name: np.asarray(value).copy() for name, value in model.data.values.items()}
    allocation = optimize_budget(model, results, quantity="expected", spend_to_rf=conversion, batch_size=3)

    target = (results["posterior"]["coefficient"].values.astype(float) ** 2).mean(axis=(0, 1))
    direction = np.linalg.solve(curvature, np.ones(3))
    expected = target - direction * (target.sum() - 20.0) / direction.sum()
    optimized = allocation["spend"].sel(allocation="optimized").values
    np.testing.assert_allclose(optimized, expected, atol=3e-4)
    np.testing.assert_array_equal(allocation.channel, ["search", "video", "audio"])
    np.testing.assert_array_equal(allocation.channel_type, ["media", "reach_frequency", "reach_frequency"])
    np.testing.assert_array_equal(allocation.chain, [3, 9])
    np.testing.assert_array_equal(allocation.draw, [10, 30])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="reference"), [6.0, 9.0, 5.0])
    np.testing.assert_allclose(
        allocation["response"].sel(allocation="optimized"), _response(results, curvature, optimized), atol=2e-4
    )
    assert allocation.attrs["reference_budget"] == pytest.approx(20.0)
    for name, original in original_inputs.items():
        np.testing.assert_array_equal(model.data.values[name], original)


def test_optimize_budget_mixed_rf_selection_keeps_unselected_frequency_channel_fixed():
    model, results, curvature = _mixed_reach_frequency_problem()
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        channels=["audio", "search"],
        bounds={"search": (0.0, 11.0), "audio": (0.0, 2.0)},
        spend_to_rf="frequency",
    )

    np.testing.assert_array_equal(allocation.channel, ["audio", "search"])
    np.testing.assert_array_equal(allocation.channel_type, ["reach_frequency", "media"])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="reference"), [5.0, 6.0])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), [2.0, 9.0], atol=2e-4)
    np.testing.assert_allclose(
        allocation["response"].sel(allocation="optimized"), _response(results, curvature, [9.0, 9.0, 2.0]), atol=2e-4
    )
    assert allocation.attrs["budget"] == pytest.approx(11.0)


@pytest.mark.parametrize("channels", [["search"], ["video", "audio"], ["audio", "search"]])
@pytest.mark.parametrize("conversion", [None, "frequency"], ids=["default", "frequency"])
def test_optimize_budget_preserves_unselected_positive_exposure_with_zero_spend(channels, conversion):
    labels = ["search", "video", "audio"]
    unselected = [name for name in labels if name not in channels]
    model, results, curvature = _mixed_reach_frequency_problem(zero_spend_channels=unselected)
    original = {name: np.asarray(value).copy() for name, value in model.data.values.items()}
    reference = np.array([6.0, 9.0, 5.0])
    selected_indices = [labels.index(name) for name in channels]
    fixed_indices = [labels.index(name) for name in unselected]
    budget = 1.25 * reference[selected_indices].sum()
    options = {} if conversion is None else {"spend_to_rf": conversion}
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        channels=channels,
        budget=budget,
        include_metrics=True,
        **options,
    )

    target = (results["posterior"]["coefficient"].values.astype(float) ** 2).mean(axis=(0, 1))
    selected_curvature = curvature[np.ix_(selected_indices, selected_indices)]
    fixed_effect = curvature[np.ix_(selected_indices, fixed_indices)] @ (
        reference[fixed_indices] - target[fixed_indices]
    )
    center = target[selected_indices] - np.linalg.solve(selected_curvature, fixed_effect)
    direction = np.linalg.solve(selected_curvature, np.ones(len(channels)))
    expected_spend = center - direction * (center.sum() - budget) / direction.sum()
    expected_exposure = reference.copy()
    expected_exposure[selected_indices] = expected_spend
    np.testing.assert_array_equal(allocation.channel, channels)
    np.testing.assert_array_equal(
        allocation.channel_type, ["media" if channel == "search" else "reach_frequency" for channel in channels]
    )
    np.testing.assert_allclose(allocation["spend"].sel(allocation="reference"), reference[selected_indices])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), expected_spend, atol=3e-4)
    np.testing.assert_allclose(
        allocation["response"].sel(allocation="reference"), _response(results, curvature, reference), atol=2e-4
    )
    np.testing.assert_allclose(
        allocation["response"].sel(allocation="optimized"), _response(results, curvature, expected_exposure), atol=2e-4
    )
    assert np.isfinite(allocation["roi"]).all()
    assert np.isfinite(allocation["marginal_roi"]).all()
    assert allocation.attrs["budget"] == pytest.approx(budget)
    assert allocation.attrs["reference_budget"] == pytest.approx(reference[selected_indices].sum())
    for name, value in original.items():
        np.testing.assert_array_equal(model.data.values[name], value)


def test_optimize_budget_mixed_rf_bounds_and_group_constraints_follow_selected_order():
    model, results, curvature = _mixed_reach_frequency_problem()
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        channels=["audio", "search", "video"],
        bounds={"search": (9.0, 12.0), "video": (0.0, 20.0), "audio": (3.0, 8.0)},
        constraints=[SpendConstraint("search_and_video", ["search", "video"], upper=0.7, units="share")],
    )

    np.testing.assert_array_equal(allocation.channel, ["audio", "search", "video"])
    np.testing.assert_array_equal(allocation.channel_type, ["reach_frequency", "media", "reach_frequency"])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), [6.0, 9.0, 5.0], atol=2e-4)
    np.testing.assert_array_equal(allocation["lower_bound"], [3.0, 9.0, 0.0])
    np.testing.assert_array_equal(allocation["upper_bound"], [8.0, 12.0, 20.0])
    np.testing.assert_array_equal(allocation["constraint_channels"], [[False, True, True]])
    np.testing.assert_allclose(allocation["constraint_spend"], [[15.0], [14.0]], atol=2e-4)
    np.testing.assert_array_equal(allocation["constraint_satisfied"], [[False], [True]])
    np.testing.assert_allclose(
        allocation["response"].sel(allocation="optimized"), _response(results, curvature, [9.0, 5.0, 6.0]), atol=2e-4
    )


def test_optimize_budget_mixed_rf_reports_paired_metrics_for_each_family():
    model, results, curvature = _mixed_reach_frequency_problem()
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        include_metrics=True,
        incremental_increase=0.2,
        spend_to_rf="frequency",
        batch_size=3,
    )
    target = results["posterior"]["coefficient"].values.astype(float) ** 2

    for label in ["reference", "optimized"]:
        metrics = allocation.sel(allocation=label)
        spend = metrics["spend"].values
        increase = metrics["incremental_spend"].values
        np.testing.assert_allclose(increase, 0.2 * spend, rtol=2e-6)
        gradient = -np.einsum("ij,...j->...i", curvature, spend - target)
        incremental = spend * gradient + 0.5 * spend**2 * np.diag(curvature)
        marginal = increase * gradient - 0.5 * increase**2 * np.diag(curvature)
        expected = {
            "incremental_response": incremental,
            "roi": incremental / spend,
            "marginal_response": marginal,
            "marginal_roi": marginal / increase,
        }
        for name, values in expected.items():
            assert allocation[name].dims == ("chain", "draw", "allocation", "channel")
            np.testing.assert_allclose(metrics[name], values, rtol=1e-5, atol=2e-4)


def test_optimize_budget_mixed_rf_custom_converters_receive_family_arrays_and_supply_gradients(monkeypatch):
    model, results, curvature = _mixed_reach_frequency_problem()

    @jax.jit
    def convert_media(spend):
        assert spend.shape == (2, 1)
        return 1.5 * spend

    @jax.jit
    def convert_reach_frequency(spend):
        assert spend.shape == (2, 2)
        frequency = 1.0 + spend / 10.0
        return 2.0 * spend / frequency, frequency

    minimize = optimization.minimize
    gradients_checked = []

    def checked_minimize(objective, initial, **kwargs):
        value, gradient = objective(initial)
        offsets = 1e-3 * np.eye(len(initial))
        numerical = np.array(
            [(objective(initial + offset)[0] - objective(initial - offset)[0]) / 2e-3 for offset in offsets]
        )
        assert np.isfinite(value)
        np.testing.assert_allclose(gradient, numerical, atol=2e-3, rtol=2e-3)
        gradients_checked.append(True)
        return minimize(objective, initial, **kwargs)

    monkeypatch.setattr(optimization, "minimize", checked_minimize)
    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        spend_to_media=convert_media,
        spend_to_rf=convert_reach_frequency,
        batch_size=3,
    )

    exposure_per_spend = np.array([1.5, 2.0, 2.0])
    target = (results["posterior"]["coefficient"].values.astype(float) ** 2).mean(axis=(0, 1))
    hessian = exposure_per_spend[:, None] * curvature * exposure_per_spend
    center = target / exposure_per_spend
    direction = np.linalg.solve(hessian, np.ones(3))
    expected = center - direction * (center.sum() - 20.0) / direction.sum()
    optimized = allocation["spend"].sel(allocation="optimized").values
    assert gradients_checked == [True]
    np.testing.assert_allclose(optimized, expected, atol=4e-4)
    np.testing.assert_allclose(
        allocation["response"].sel(allocation="optimized"),
        _response(results, curvature, exposure_per_spend * optimized),
        atol=2e-4,
    )


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"budget": 12.0, "channels": ["search"]}, [12.0]),
        ({"bounds": {"video": (3.0, 3.0), "search": (7.0, 7.0), "email": (10.0, 10.0)}}, [3.0, 7.0, 10.0]),
        ({"bounds": {"video": (4.0, 4.0), "search": (0.0, 20.0), "email": (6.0, 6.0)}}, [4.0, 10.0, 6.0]),
        ({"bounds": (0.0, 20 / 3)}, [20 / 3, 20 / 3, 20 / 3]),
        ({"bounds": (20 / 3, 40.0)}, [20 / 3, 20 / 3, 20 / 3]),
        (
            {
                "budget": 1074.35,
                "channels": ["video", "search"],
                "bounds": {"video": (505.61, 505.61), "search": (568.74, 568.74)},
            },
            [505.61, 568.74],
        ),
    ],
)
def test_optimize_budget_evaluates_unique_feasible_allocations_without_a_solver(monkeypatch, options, expected):
    model, results, _ = _problem()

    def unexpected_solver(*args, **kwargs):
        raise AssertionError("A uniquely determined allocation does not require optimization")

    monkeypatch.setattr(optimization, "minimize", unexpected_solver)
    allocation = _optimize(model, results, **options)
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), expected)
    assert allocation.attrs["iterations"] == 0
    assert np.all(np.isfinite(allocation["response"].values))


@pytest.mark.parametrize("budget", [0.0, -1.0, np.inf, np.nan, True, [20.0]])
def test_optimize_budget_rejects_invalid_total_budgets(budget):
    model, results, _ = _problem()
    with pytest.raises((TypeError, ValueError)):
        _optimize(model, results, budget=budget)


@pytest.mark.parametrize(
    "bounds",
    [
        (-1.0, 40.0),
        (10.0, 5.0),
        (0.0, np.inf),
        (np.nan, 40.0),
        (True, 40.0),
        (0.0,),
        (0.0, 20.0, 40.0),
        {"video": (0.0, 40.0)},
        {"video": (0.0, 40.0), "search": (0.0, 40.0), "unknown": (0.0, 40.0)},
        {"video": (0.0, 40.0), "search": (0.0, 40.0), "email": (0.0, 40.0), "extra": (0.0, 40.0)},
        (10.0, 40.0),
        (0.0, 5.0),
    ],
)
def test_optimize_budget_rejects_invalid_or_infeasible_bounds(bounds):
    model, results, _ = _problem()
    with pytest.raises((TypeError, ValueError)):
        _optimize(model, results, bounds=bounds)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("spend_constraint_lower", -0.1),
        ("spend_constraint_upper", -0.1),
        ("spend_constraint_lower", 1.1),
        ("spend_constraint_lower", np.nan),
        ("spend_constraint_upper", np.inf),
        ("spend_constraint_lower", True),
        ("spend_constraint_upper", True),
        ("spend_constraint_lower", [0.5]),
        ("spend_constraint_upper", [[0.5, 0.5, 0.5]]),
        ("spend_constraint_upper", [0.5, np.nan, 0.5]),
        ("spend_constraint_lower", [0.5, True, 0.5]),
        ("spend_constraint_upper", [0.5, -0.1, 0.5]),
        ("spend_constraint_lower", [0.5, 1.1, 0.5]),
    ],
)
def test_optimize_budget_rejects_invalid_relative_constraints(name, value):
    model, results, _ = _problem()
    with pytest.raises(ValueError, match=name):
        optimize_budget(model, results, quantity="expected", **{name: value})


def test_optimize_budget_rejects_nonfinite_bounds_from_finite_relative_constraints():
    model, results, _ = _problem()
    with pytest.raises(ValueError, match="nonfinite bounds"):
        optimize_budget(model, results, quantity="expected", spend_constraint_upper=np.finfo(float).max)


@pytest.mark.parametrize("name", ["spend_constraint_lower", "spend_constraint_upper"])
def test_optimize_budget_requires_one_constraint_per_selected_channel(name):
    model, results, _ = _problem()
    with pytest.raises(ValueError, match=name):
        optimize_budget(
            model,
            results,
            quantity="expected",
            channels=["search", "video"],
            **{name: [0.5, 0.5, 0.5]},
        )


@pytest.mark.parametrize(
    "constraints",
    [
        {"spend_constraint_lower": 0.5},
        {"spend_constraint_upper": 0.5},
        {"spend_constraint_lower": 0.0, "spend_constraint_upper": 0.0},
    ],
)
def test_optimize_budget_rejects_combined_monetary_and_relative_bounds(constraints):
    model, results, _ = _problem()
    with pytest.raises(ValueError, match="bounds"):
        optimize_budget(model, results, quantity="expected", bounds=(0.0, 20.0), **constraints)


@pytest.mark.parametrize(
    "initial_spend",
    [
        {"video": 6.0, "search": 9.0},
        {"video": 6.0, "search": 9.0, "email": 5.0, "extra": 0.0},
        {"video": 6.0, "search": 9.0, "email": 4.0},
        {"video": -1.0, "search": 16.0, "email": 5.0},
        {"video": np.nan, "search": 9.0, "email": 5.0},
        {"video": np.inf, "search": 9.0, "email": 5.0},
        {"video": True, "search": 14.0, "email": 5.0},
        [6.0, 9.0, 5.0],
    ],
)
def test_optimize_budget_rejects_invalid_initial_allocations(initial_spend):
    model, results, _ = _problem()
    with pytest.raises((TypeError, ValueError)):
        _optimize(model, results, initial_spend=initial_spend)


def test_optimize_budget_rejects_initial_allocations_outside_channel_bounds():
    model, results, _ = _problem()
    with pytest.raises(ValueError):
        _optimize(
            model,
            results,
            bounds={"video": (0.0, 5.0), "search": (0.0, 20.0), "email": (0.0, 20.0)},
            initial_spend={"video": 6.0, "search": 9.0, "email": 5.0},
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [("maxiter", 0), ("maxiter", 1.5), ("maxiter", True), ("tolerance", 0.0), ("tolerance", np.nan)],
)
def test_optimize_budget_rejects_invalid_solver_controls(name, value):
    model, results, _ = _problem()
    with pytest.raises((TypeError, ValueError)):
        _optimize(model, results, **{name: value})


def test_optimize_budget_reports_solver_failure(monkeypatch):
    model, results, _ = _problem()

    def failed_solver(fun, x0, **kwargs):
        return OptimizeResult(x=x0, success=False, message="Iteration limit reached", nit=1)

    monkeypatch.setattr(optimization, "minimize", failed_solver)
    with pytest.raises(RuntimeError, match="Iteration limit"):
        _optimize(model, results)


def test_optimize_budget_checks_final_feasibility_even_when_solver_reports_success(monkeypatch):
    model, results, _ = _problem()

    def infeasible_solver(fun, x0, **kwargs):
        return OptimizeResult(x=np.zeros_like(x0), success=True, message="Finished", nit=1, nfev=1)

    monkeypatch.setattr(optimization, "minimize", infeasible_solver)
    with pytest.raises(RuntimeError):
        _optimize(model, results)


@pytest.mark.parametrize("bad_gradient", [False, True])
def test_optimize_budget_rejects_nonfinite_objectives_and_gradients(bad_gradient):
    def transformed(media, coefficient):
        value = jnp.sqrt(media.sum() - 20.0) if bad_gradient else jnp.asarray(jnp.nan)
        return {"expected": jnp.full(media.shape[0], value + 0.0 * coefficient.sum())}

    model, results, _ = _problem(transformed=transformed)
    with pytest.raises(ValueError):
        _optimize(model, results)


def test_optimize_budget_ignores_large_terms_constant_under_the_budget_constraint():
    frame = pl.DataFrame({"week": [1], "video": [0.5], "search": [0.5]})
    data = prepare_data(frame, time="week", media=["video", "search"], spend=["video", "search"])

    def transformed(media, spend, coefficient):
        response = 1000.0 * spend.sum(axis=-1) + coefficient * media[..., 0] - media[..., 0] ** 2
        return {"expected": response}

    model = Model(
        parameters={"coefficient": Real()},
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=transformed,
    )
    results = _collect_results({"coefficient": np.array([[2.0]], dtype=np.float32)}, data=data)
    allocation = _optimize(model, results, budget=1.0, bounds=(0.0, 1.0))
    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), [1.0, 0.0], atol=2e-3)
    np.testing.assert_allclose(allocation["response_change"], 0.25, atol=2e-4)


@pytest.mark.parametrize("saturation", [hill_saturation, root_saturation], ids=["hill", "root"])
@pytest.mark.parametrize("initial", [None, {"video": 0.0, "search": 1.0}, {"video": 1.0, "search": 0.0}])
@pytest.mark.parametrize("utility_function", [None, jnp.mean], ids=["default", "custom_mean"])
@pytest.mark.parametrize("max_lag,retention", [(0, 0.0), (1, 0.0), (1, 0.5), (3, 0.5)])
def test_optimize_budget_recovers_concave_optimum_when_solver_reaches_zero(
    saturation, initial, utility_function, max_lag, retention
):
    n_periods = max_lag + 1
    frame = pl.DataFrame(
        {"week": np.arange(n_periods), "video": np.full(n_periods, 0.5 / n_periods), "search": 0.5 / n_periods}
    )
    data = prepare_data(frame, time="week", media=["video", "search"], spend=["video", "search"])

    def hill_response(
        media,
        paid_media_coefficient,
        paid_media_retention,
        paid_media_half_saturation,
        paid_media_slope,
    ):
        carried = geometric_adstock(media, alpha=paid_media_retention, max_lag=max_lag)
        response = hill_saturation(carried, half_saturation=paid_media_half_saturation, slope=paid_media_slope)
        return {"expected": response @ paid_media_coefficient}

    def root_response(media, paid_media_coefficient, paid_media_retention, paid_media_exponent):
        carried = geometric_adstock(media, alpha=paid_media_retention, max_lag=max_lag)
        return {"expected": root_saturation(carried, exponent=paid_media_exponent) @ paid_media_coefficient}

    declarations = {
        "paid_media_coefficient": Positive(dims="channel"),
        "paid_media_retention": Interval(0.0, 1.0, dims="channel"),
    }
    if saturation is hill_saturation:
        declarations.update(
            paid_media_half_saturation=Positive(dims="channel"),
            paid_media_slope=Positive(dims="channel"),
        )
    else:
        declarations["paid_media_exponent"] = Interval(0.0, 1.0, dims="channel")

    model = Model(
        parameters=declarations,
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=hill_response if saturation is hill_saturation else root_response,
    )
    parameters = {"paid_media_coefficient": [1.0, 3.0], "paid_media_retention": [retention, retention]}
    if saturation is hill_saturation:
        parameters.update(
            paid_media_coefficient=[1.0, 6.0],
            paid_media_half_saturation=[1.0, 1.0],
            paid_media_slope=[0.5, 0.5],
        )
    else:
        parameters["paid_media_exponent"] = [0.5, 0.5]
    posterior = {name: jnp.array([[value]]) for name, value in parameters.items()}
    results = _collect_results(posterior, data=data, dims=dict.fromkeys(parameters, ("channel",)))

    allocation = optimize_budget(
        model, results, quantity="expected", initial_spend=initial, utility_function=utility_function
    )

    # Evaluate the closed-form concave curves independently on a fine allocation grid.
    grid = np.linspace(0.0, 1.0, 10_001)
    weights = retention ** np.arange(max_lag + 1)
    carryover = np.convolve(np.full(n_periods, 1 / n_periods), weights / weights.sum())[:n_periods]
    roots = np.sqrt(carryover[:, None, None] * np.stack((grid, 1 - grid), axis=-1))
    responses = roots / (1 + roots) if saturation is hill_saturation else roots
    expected = (responses @ np.asarray(parameters["paid_media_coefficient"])).sum(axis=0)
    optimized = allocation["spend"].sel(allocation="optimized").values
    np.testing.assert_allclose(optimized, [grid[expected.argmax()], 1 - grid[expected.argmax()]], atol=2e-3)
    np.testing.assert_allclose(allocation["response"].sel(allocation="optimized"), expected.max(), atol=1e-5)
    np.testing.assert_array_equal(allocation["lower_bound"], [0.0, 0.0])
    np.testing.assert_allclose(optimized.sum(), 1.0, atol=1e-8)
    assert allocation.attrs["success"]


def test_optimize_budget_finds_an_optimal_share_smaller_than_the_finite_difference_step():
    model, results = _root_response_problem([0.009, 1.0])

    allocation = optimize_budget(model, results, quantity="expected", budget=1.0, bounds=(0.0, 1.0))

    # Equal marginal returns solve 0.009 / (2 sqrt(x)) = 1 / (2 sqrt(1 - x)) for a
    # unique optimum at 0.009**2 / (1 + 0.009**2), far below the difference step.
    optimum = 0.009**2 / (1 + 0.009**2)
    optimized = allocation["spend"].sel(allocation="optimized").values
    boundary_response = 0.009 * np.sqrt(0.0) + np.sqrt(1.0)
    np.testing.assert_allclose(optimized, [optimum, 1.0 - optimum], atol=3e-5)
    assert allocation["response"].sel(allocation="optimized").values.min() > boundary_response
    assert allocation.attrs["success"]


def test_optimize_budget_keeps_an_unresponsive_channel_at_a_zero_share():
    model, results = _root_response_problem([0.0, 1.0])

    allocation = optimize_budget(model, results, quantity="expected", budget=1.0, bounds=(0.0, 1.0))

    # A zero weight makes the video response exactly zero at every spend, so no
    # one-sided estimate may push spending away from the lower bound.
    optimized = allocation["spend"].sel(allocation="optimized").values
    np.testing.assert_allclose(optimized, [0.0, 1.0], atol=1e-10)
    np.testing.assert_allclose(allocation["response"].sel(allocation="optimized"), 1.0, atol=1e-6)
    assert allocation.attrs["success"]


def test_optimize_budget_converges_on_a_binding_positive_lower_bound():
    model, results = _root_response_problem([1.0, 1.2])

    allocation = optimize_budget(
        model,
        results,
        quantity="expected",
        budget=1.0,
        bounds={"video": (0.45, 1.0), "search": (0.0, 1.0)},
    )

    # Equal marginal returns place the unconstrained optimum at 1 / (1 + 1.2**2),
    # below the 0.45 floor, so the concave response peaks on that bound itself and
    # the exact analytic gradient must hold the solver there.
    unconstrained = 1.0 / (1.0 + 1.2**2)
    optimized = allocation["spend"].sel(allocation="optimized").values
    peak = np.sqrt(0.45) + 1.2 * np.sqrt(0.55)
    assert unconstrained < 0.45
    np.testing.assert_allclose(optimized, [0.45, 0.55], atol=1e-8)
    np.testing.assert_allclose(allocation["response"].sel(allocation="optimized"), peak, atol=1e-6)
    assert allocation.attrs["success"]


def test_optimize_budget_reallocates_integer_exposures_and_preserves_a_zero_optimum():
    frame = pl.DataFrame({"week": [1], "video": [1], "search": [1], "video_cost": [1.0], "search_cost": [1.0]})
    data = prepare_data(frame, time="week", media=["video", "search"], spend=["video_cost", "search_cost"])
    model = Model(
        parameters={"coefficient": Real((2,))},
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=lambda media, coefficient: {"expected": media @ coefficient},
        dims={"coefficient": ("channel",)},
    )
    results = _collect_results(
        {"coefficient": jnp.array([[[1.0, 3.0]]])}, data=data, dims={"coefficient": ("channel",)}
    )

    allocation = optimize_budget(model, results, quantity="expected")

    np.testing.assert_allclose(allocation["spend"].sel(allocation="optimized"), [0.0, 2.0], atol=1e-8)
    np.testing.assert_allclose(allocation["response"].sel(allocation="optimized"), 6.0, atol=1e-6)
    np.testing.assert_allclose(allocation["response_change"], 2.0, atol=1e-6)


def test_optimize_budget_uses_separate_spending_and_carryover_measurement_periods():
    frame = pl.DataFrame(
        {
            "week": [0, 1, 2, 3],
            "video": [8.0, 4.0, 2.0, 5.0],
            "search": [10.0, 6.0, 3.0, 7.0],
            "video_cost": [8.0, 4.0, 2.0, 5.0],
            "search_cost": [10.0, 6.0, 3.0, 7.0],
        }
    )
    data = prepare_data(
        frame.filter(pl.col("week") > 0),
        time="week",
        media=["video", "search"],
        spend=["video_cost", "search_cost"],
        media_history=frame.filter(pl.col("week") == 0),
    )

    def transformed(media, coefficient):
        carried = media[1:] + media[:-1] * jnp.array([0.5, 0.25])
        return {"expected": jnp.log1p(carried) @ coefficient}

    model = Model(
        parameters={"coefficient": Real((2,))},
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=transformed,
        dims={"coefficient": ("channel",)},
    )
    coefficient = np.array([[[1.0, 3.0], [3.0, 5.0]]], dtype=np.float32)
    results = _collect_results({"coefficient": coefficient}, data=data, dims={"coefficient": ("channel",)})
    allocation = _optimize(
        model,
        results,
        budget=10.0,
        bounds=(0.0, 10.0),
        spend_periods=[1],
        response_periods=[2],
        include_metrics=True,
        incremental_increase=0.25,
    )
    optimized = allocation["spend"].sel(allocation="optimized").values
    np.testing.assert_allclose(optimized, [14 / 3, 16 / 3], rtol=2e-3, atol=1e-3)
    np.testing.assert_array_equal(allocation.spend_period, [1])
    np.testing.assert_array_equal(allocation.response_period, [2])
    np.testing.assert_allclose(allocation["spend"].sel(allocation="reference"), [4, 6])
    for name, spend in [("reference", np.array([4.0, 6.0])), ("optimized", optimized)]:
        expected = np.einsum("i,...i->...", np.log1p(np.array([2.0, 3.0]) + [0.5, 0.25] * spend), coefficient)
        np.testing.assert_allclose(allocation["response"].sel(allocation=name), expected, rtol=2e-6)

        for index, channel in enumerate(["video", "search"]):
            metrics = allocation.sel(allocation=name, channel=channel)
            zero = spend.copy()
            zero[index] = 0.0
            increased = spend.copy()
            increased[index] += float(metrics["incremental_spend"])
            removed_response = np.einsum(
                "i,...i->...", np.log1p(np.array([2.0, 3.0]) + [0.5, 0.25] * zero), coefficient
            )
            increased_response = np.einsum(
                "i,...i->...", np.log1p(np.array([2.0, 3.0]) + [0.5, 0.25] * increased), coefficient
            )
            np.testing.assert_allclose(metrics["incremental_response"], expected - removed_response, atol=2e-6)
            np.testing.assert_allclose(metrics["marginal_response"], increased_response - expected, atol=2e-6)
            np.testing.assert_allclose(metrics["roi"], (expected - removed_response) / spend[index], atol=2e-6)
            np.testing.assert_allclose(
                metrics["marginal_roi"],
                (increased_response - expected) / float(metrics["incremental_spend"]),
                atol=2e-6,
            )


@pytest.mark.slow
@pytest.mark.parametrize("infer_budget", [False, True])
def test_optimize_budget_recomputes_media_transformations_with_fitted_group_scaling(infer_budget):
    rows = []
    exposures = np.array([[8.0, 9.0], [1.0, 7.0], [4.0, 2.0], [0.0, 6.0], [8.0, 1.0]])
    for week, exposure in enumerate(exposures):
        for group, population, multiplier in [("east", 100.0, 1.0), ("west", 250.0, 2.0)]:
            rows.append(
                {
                    "week": week,
                    "region": group,
                    "population": population,
                    "video": exposure[0] * multiplier,
                    "search": exposure[1] * multiplier,
                    "video_cost": exposure[0] * multiplier / 2,
                    "search_cost": exposure[1] * multiplier / 3,
                }
            )
    frame = pl.DataFrame(rows)
    data = prepare_data(
        frame.filter(pl.col("week") > 0),
        time="week",
        groups=["region"],
        population="population",
        media=["video", "search"],
        spend=["video_cost", "search_cost"],
        media_history=frame.filter(pl.col("week") == 0),
    )
    scaling = fit_data_scaling(data, adjust_population=True)

    def transformed(
        media,
        spend,
        paid_media_coefficient,
        paid_media_retention,
        paid_media_half_saturation,
        paid_media_slope,
    ):
        carried = geometric_adstock(media, alpha=paid_media_retention, max_lag=1)
        response = hill_saturation(carried, half_saturation=paid_media_half_saturation, slope=paid_media_slope)[
            -spend.shape[0] :
        ]
        return {"expected": response @ paid_media_coefficient}

    model = Model(
        parameters={
            "paid_media_coefficient": Positive(dims="channel"),
            "paid_media_retention": Interval(0.0, 1.0, dims="channel"),
            "paid_media_half_saturation": Positive(dims="channel"),
            "paid_media_slope": Positive(dims="channel"),
        },
        log_density=lambda expected: expected.sum(),
        data=Data(data, scaling=scaling),
        transformed_parameters=transformed,
    )
    parameters = {
        "paid_media_coefficient": [[0.8, 1.2], [1.0, 0.9], [1.2, 1.4], [0.9, 1.1]],
        "paid_media_retention": [[0.3, 0.6], [0.2, 0.4], [0.4, 0.7], [0.25, 0.5]],
        "paid_media_half_saturation": [[0.8, 1.2], [1.0, 0.9], [0.7, 1.1], [0.9, 1.0]],
        "paid_media_slope": np.ones((4, 2)),
    }
    posterior = {name: np.asarray(value, dtype=np.float32).reshape(2, 2, 2) for name, value in parameters.items()}
    results = _collect_results(posterior, data=data, dims=dict.fromkeys(parameters, ("channel",)))
    reference = data.arrays["spend"].sum(axis=(0, 1))
    budget = float(reference.sum())
    bounds = (0.15 * budget, 0.85 * budget)
    allocation = _optimize(
        model,
        results,
        budget=None if infer_budget else budget,
        bounds=bounds,
        batch_size=3,
        include_metrics=True,
        incremental_increase=0.25,
    )
    assert allocation.attrs["budget"] == pytest.approx(budget)
    optimized = allocation["spend"].sel(allocation="optimized").values

    flattened = {name: jnp.asarray(value.reshape(4, 2)) for name, value in posterior.items()}
    evaluate = jax.jit(
        lambda inputs: jax.vmap(lambda draw: model._blocks.evaluate_transformed(draw, inputs)["expected"].sum())(
            flattened
        )
    )

    def direct_response(spend):
        arrays = {name: value.copy() for name, value in data.arrays.items()}
        multiplier = np.asarray(spend) / reference
        arrays["spend"] *= multiplier
        arrays["media"][1:] *= multiplier
        inputs, _ = model._prepare_data(replace(data, arrays=arrays))
        return np.asarray(evaluate(inputs)).reshape(2, 2)

    grid = np.linspace(*bounds, 129)
    grid_means = np.array([direct_response([video, budget - video]).mean() for video in grid])
    expected = direct_response(optimized)
    expected_reference = direct_response(reference)
    grid_step = grid[1] - grid[0]
    assert abs(optimized[0] - grid[np.argmax(grid_means)]) <= 2 * grid_step
    assert expected.mean() >= grid_means.max() - 2e-5
    assert expected.mean() >= expected_reference.mean() - 2e-5
    np.testing.assert_allclose(allocation["response"].sel(allocation="optimized"), expected, rtol=2e-6)
    np.testing.assert_allclose(allocation["response"].sel(allocation="reference"), expected_reference, rtol=2e-6)
    np.testing.assert_allclose(allocation["response_change"], expected - expected_reference, atol=3e-6)

    for label, spend, expected_response in [
        ("reference", reference, expected_reference),
        ("optimized", optimized, expected),
    ]:
        for index, channel in enumerate(data.channels):
            metrics = allocation.sel(allocation=label, channel=channel)
            zero = spend.copy()
            zero[index] = 0.0
            increased = spend.copy()
            increased[index] += float(metrics["incremental_spend"])
            removed = expected_response - direct_response(zero)
            marginal = direct_response(increased) - expected_response

            np.testing.assert_allclose(metrics["incremental_response"], removed, atol=5e-6)
            np.testing.assert_allclose(metrics["marginal_response"], marginal, atol=5e-6)
            np.testing.assert_allclose(metrics["roi"], removed / spend[index], atol=2e-6)
            np.testing.assert_allclose(
                metrics["marginal_roi"], marginal / float(metrics["incremental_spend"]), atol=2e-6
            )


def _breakdown_problem(*, compound_groups=False):
    media = np.arange(1.0, 19.0).reshape(3, 2, 3) / 4
    frame = pl.DataFrame(
        {
            "week": np.repeat([1, 2, 3], 2),
            "region": ["east", "west"] * 3,
            "store": ["large", "small"] * 3,
            **{channel: media[..., index].ravel() for index, channel in enumerate(["video", "search", "email"])},
        }
    )
    data = prepare_data(
        frame,
        time="week",
        groups=["region", "store"] if compound_groups else ["region"],
        media=["video", "search", "email"],
        spend=["video", "search", "email"],
    )

    def transformed(media, coefficient):
        carried = media + 0.3 * jnp.concatenate((jnp.zeros_like(media[:1]), media[:-1]))
        local = jnp.log1p(carried) @ coefficient
        spillover = (jnp.log1p(carried.sum(axis=1)) @ coefficient)[:, None]
        return {"expected": local + 0.1 * spillover}

    model = Model(
        parameters={"coefficient": Real(dims="channel")},
        log_density=lambda expected: expected.sum(),
        data=data,
        transformed_parameters=transformed,
    )
    coefficient = np.array(
        [[[1.0, 2.0, 3.0], [1.5, 1.0, 2.5], [2.0, 1.5, 2.0]], [[2.5, 2.0, 1.0], [1.0, 2.5, 3.0], [2.0, 1.0, 3.0]]],
        dtype=np.float32,
    )
    results = _collect_results(
        {"coefficient": coefficient},
        data=data,
        dims={"coefficient": ("channel",)},
        coords={"chain": [3, 9], "draw": [10, 20, 30]},
    )
    return model, results, media, coefficient


@pytest.mark.slow
@pytest.mark.parametrize("by", ["time", "group", ("group", "time")])
@pytest.mark.parametrize("include_metrics", [False, True])
def test_optimize_budget_breakdowns_preserve_joint_allocation_and_aggregate_utility(by, include_metrics):
    model, results, media, coefficient = _breakdown_problem()

    def utility(response):
        assert response.shape == (2, 3)
        return response.mean() - 0.01 * response.var()

    options = {
        "quantity": "expected",
        "channels": ["email", "video"],
        "spend_periods": [1, 2],
        "response_periods": [2, 3],
        "constraints": [SpendConstraint("video_cap", ["video"], upper=0.7, units="share")],
        "utility_function": utility,
        "include_metrics": include_metrics,
        "incremental_increase": 0.2,
        "batch_size": 4,
    }
    aggregate = optimize_budget(model, results, **options)
    detailed = optimize_budget(model, results, by=by, **options)
    retained = tuple(name for name in ("time", "group") if name in by)

    assert detailed["response"].dims == ("chain", "draw", "allocation", *retained)
    assert detailed["response_change"].dims == ("chain", "draw", *retained)
    assert detailed.attrs == aggregate.attrs
    np.testing.assert_array_equal(detailed.chain, [3, 9])
    np.testing.assert_array_equal(detailed.draw, [10, 20, 30])
    np.testing.assert_array_equal(detailed.channel, ["email", "video"])
    np.testing.assert_array_equal(detailed.spend_period, [1, 2])
    np.testing.assert_array_equal(detailed.response_period, [2, 3])
    if "time" in retained:
        np.testing.assert_array_equal(detailed.time, [2, 3])
    if "group" in retained:
        np.testing.assert_array_equal(detailed.group, ["east", "west"])

    detailed_variables = {"response", "response_change", "incremental_response", "marginal_response"}
    for name in aggregate.data_vars:
        if name in detailed_variables:
            xr.testing.assert_allclose(detailed[name].sum(retained), aggregate[name], rtol=2e-5, atol=2e-5)
        else:
            xr.testing.assert_allclose(detailed[name], aggregate[name], rtol=2e-5, atol=2e-5)
    xr.testing.assert_equal(detailed["spend"], aggregate["spend"])
    xr.testing.assert_equal(detailed["utility"], aggregate["utility"])
    if include_metrics:
        for name in ("incremental_response", "marginal_response"):
            assert detailed[name].dims == ("chain", "draw", "allocation", *retained, "channel")
        for name in ("roi", "marginal_roi"):
            assert detailed[name].dims == ("chain", "draw", "allocation", "channel")
    else:
        assert "incremental_response" not in detailed

    expected = []
    for label in ["reference", "optimized"]:
        scenario = media.copy()
        reference_spend = media[:2].sum(axis=(0, 1))
        allocation = detailed["spend"].sel(allocation=label).values
        for index, spend in zip([2, 0], allocation, strict=True):
            scenario[:2, :, index] *= spend / reference_spend[index]
        np.testing.assert_array_equal(scenario[..., 1], media[..., 1])

        # Retain the joint intervention and its cross-region spillover before
        # selecting measurement dates or summing observation axes.
        carried = scenario.copy()
        carried[1:] += 0.3 * scenario[:-1]
        local = np.einsum("tgc,abc->abtg", np.log1p(carried), coefficient)
        spillover = np.einsum("tc,abc->abt", np.log1p(carried.sum(axis=1)), coefficient)
        response = (local + 0.1 * spillover[..., None])[:, :, 1:]
        axes = tuple(axis for axis, name in [(2, "time"), (3, "group")] if name not in retained)
        expected.append(response.sum(axis=axes))

    np.testing.assert_allclose(detailed["response"], np.stack(expected, axis=2), rtol=2e-6)
    np.testing.assert_allclose(detailed["response_change"], expected[1] - expected[0], atol=2e-6)


def test_optimize_budget_breakdowns_retain_compound_group_coordinates():
    model, results, _, _ = _breakdown_problem(compound_groups=True)
    detailed = optimize_budget(
        model,
        results,
        quantity="expected",
        by=("time", "group"),
        spend_constraint_lower=0.0,
        spend_constraint_upper=0.0,
    )

    np.testing.assert_array_equal(detailed.group, [0, 1])
    np.testing.assert_array_equal(detailed.group_region, ["east", "west"])
    np.testing.assert_array_equal(detailed.group_store, ["large", "small"])
    assert detailed.group_region.dims == ("group",)
    assert detailed.group_store.dims == ("group",)
    np.testing.assert_allclose(detailed["response_change"], np.zeros((2, 3, 3, 2)), atol=1e-5)


@pytest.mark.parametrize("by", [None, [], ()])
def test_optimize_budget_empty_breakdown_preserves_default_results(by):
    model, results, _ = _problem()
    options = {"spend_constraint_lower": 0.0, "spend_constraint_upper": 0.0, "bounds": None}
    expected = _optimize(model, results, **options)
    actual = _optimize(model, results, by=by, **options)

    xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("by", ["region", ["time", "time"], ["time", 1], 1, True, {"time"}, "group"])
def test_optimize_budget_rejects_invalid_breakdown_before_solver(monkeypatch, by):
    model, results, _ = _problem()

    def unexpected_solver(*args, **kwargs):
        raise AssertionError("Invalid breakdowns must fail before optimization")

    monkeypatch.setattr(optimization, "minimize", unexpected_solver)
    with pytest.raises(ValueError, match=r"by|group"):
        _optimize(model, results, by=by)


@pytest.mark.slow
@pytest.mark.parametrize("channels", [None, ["email", "video"]])
@pytest.mark.parametrize("exposure_per_spend", [1.0, 2.0])
def test_optimize_budget_reports_paired_channel_metrics_at_each_joint_allocation(channels, exposure_per_spend):
    model, results, curvature = _problem()
    conversion = "proportional" if exposure_per_spend == 1.0 else lambda spend: exposure_per_spend * spend
    plain = _optimize(model, results, channels=channels, spend_to_media=conversion, batch_size=3)
    reported = _optimize(
        model,
        results,
        channels=channels,
        spend_to_media=conversion,
        include_metrics=True,
        incremental_increase=0.2,
        batch_size=3,
    )

    xr.testing.assert_equal(reported.drop_vars(set(reported.data_vars) - set(plain.data_vars)), plain)
    assert reported.attrs["incremental_increase"] == 0.2
    assert {name: value for name, value in reported.attrs.items() if name != "incremental_increase"} == plain.attrs
    assert reported["incremental_spend"].dims == ("allocation", "channel")
    names = ["video", "search", "email"]
    selected = names if channels is None else channels
    indices = [names.index(name) for name in selected]
    np.testing.assert_array_equal(reported.channel, selected)
    np.testing.assert_array_equal(reported.chain, [3, 9])
    np.testing.assert_array_equal(reported.draw, [10, 30])
    target = results["posterior"]["coefficient"].values.astype(float) ** 2
    reference_metrics = media_metrics(
        model,
        results,
        quantity="expected",
        channels=channels,
        spend_to_media=conversion,
        incremental_increase=0.2,
        batch_size=3,
    )
    for name in [
        "incremental_response",
        "roi",
        "marginal_response",
        "marginal_roi",
        "incremental_spend",
        "cost_per_incremental_response",
        "spend_share",
        "exposure",
        "effectiveness",
    ]:
        xr.testing.assert_allclose(reported[name].sel(allocation="reference", drop=True), reference_metrics[name])

    for label in ["reference", "optimized"]:
        full_spend = np.array([6.0, 9.0, 5.0])
        spend = reported["spend"].sel(allocation=label).values
        full_spend[indices] = spend
        increase = reported["incremental_spend"].sel(allocation=label).values
        np.testing.assert_allclose(increase, 0.2 * spend, rtol=2e-6)

        # Closed-form differences retain cross-channel interactions without
        # evaluating the model or subtracting rounded response totals.
        gradient = (
            -exposure_per_spend
            * np.einsum("ij,...j->...i", curvature, exposure_per_spend * full_spend - target)[..., indices]
        )
        diagonal = exposure_per_spend**2 * np.diag(curvature)[indices]
        incremental = spend * gradient + 0.5 * spend**2 * diagonal
        marginal = increase * gradient - 0.5 * increase**2 * diagonal
        expected = {
            "incremental_response": incremental,
            "roi": incremental / spend,
            "marginal_response": marginal,
            "marginal_roi": marginal / increase,
            "effectiveness": incremental / (exposure_per_spend * spend),
        }
        np.testing.assert_allclose(reported["exposure"].sel(allocation=label), exposure_per_spend * spend, rtol=2e-6)

        for name, values in expected.items():
            assert reported[name].dims == ("chain", "draw", "allocation", "channel")
            np.testing.assert_allclose(reported[name].sel(allocation=label), values, rtol=2e-5, atol=2e-4)
        np.testing.assert_allclose(
            reported["response"].sel(allocation=label),
            _response(results, curvature, full_spend * exposure_per_spend),
            atol=2e-4,
        )


def test_optimize_budget_reports_undefined_returns_for_zero_spend_without_rejecting_allocation():
    model, results, _ = _problem(transformed=lambda media, coefficient: {"expected": media @ coefficient**2})
    reported = _optimize(
        model,
        results,
        bounds={"video": (0.0, 0.0), "search": (20.0, 20.0), "email": (0.0, 0.0)},
        include_metrics=True,
    )

    optimized = reported.sel(allocation="optimized")
    np.testing.assert_array_equal(optimized["spend"], [0.0, 20.0, 0.0])
    inactive = optimized.sel(channel=["video", "email"])
    for name in ["incremental_response", "marginal_response", "incremental_spend"]:
        np.testing.assert_array_equal(inactive[name], np.zeros(inactive[name].shape))
    np.testing.assert_array_equal(inactive["exposure"], [0.0, 0.0])
    for name in ["roi", "marginal_roi", "effectiveness"]:
        assert np.isnan(inactive[name]).all()
        np.testing.assert_allclose(
            optimized[name].sel(channel="search"),
            results["posterior"]["coefficient"].sel(channel="search") ** 2,
            rtol=2e-5,
        )
        assert np.isfinite(reported[name].sel(allocation="reference")).all()


def test_optimize_budget_does_not_evaluate_channel_metrics_unless_requested(monkeypatch):
    def unexpected_metrics(*args, **kwargs):
        raise AssertionError("Channel metrics should only run when requested")

    monkeypatch.setattr(optimization, "_allocation_metrics", unexpected_metrics)
    model, results, _ = _problem()
    default = _optimize(model, results, spend_constraint_lower=0.0, spend_constraint_upper=0.0, bounds=None)
    explicit = _optimize(
        model,
        results,
        include_metrics=False,
        spend_constraint_lower=0.0,
        spend_constraint_upper=0.0,
        bounds=None,
    )

    xr.testing.assert_identical(default, explicit)
    assert "roi" not in default
    assert "incremental_increase" not in default.attrs


@pytest.mark.parametrize("include_metrics", [None, 0, 1, "yes"])
def test_optimize_budget_rejects_invalid_include_metrics(include_metrics):
    model, results, _ = _problem()
    with pytest.raises((TypeError, ValueError), match="include_metrics"):
        _optimize(model, results, include_metrics=include_metrics)


@pytest.mark.parametrize("increase", [0.0, -0.1, np.nan, np.inf, True, "0.01"])
def test_optimize_budget_rejects_invalid_metric_increases(increase):
    model, results, _ = _problem()
    with pytest.raises(ValueError, match="incremental_increase"):
        _optimize(model, results, include_metrics=True, incremental_increase=increase)


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
def test_optimize_budget_rejects_unrepresentable_positive_spend_increases(x64):
    with jax.enable_x64(x64):
        model, results, _ = _problem()
        # Choose an increase that rounds away in the model's actual precision.
        increase = np.finfo(model._dtype).eps / 8

        with pytest.raises(ValueError, match="too small for the model precision"):
            _optimize(
                model,
                results,
                include_metrics=True,
                incremental_increase=increase,
                spend_constraint_lower=0.0,
                spend_constraint_upper=0.0,
                bounds=None,
            )
