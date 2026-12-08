"""Tests for explicit deterministic calculations in JAX probability models."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from mmmjax import Model, Positive, Real, fourier_features, normal, normal_rng, prepare_data


def _features(time, period, order):
    angles = 2 * np.pi * np.asarray(time, dtype=np.float64)[:, None] * np.arange(1, order + 1) / period
    return np.concatenate((np.sin(angles), np.cos(angles)), axis=1)


def _normal(values, scale=1.0):
    values = np.asarray(values, dtype=np.float64)
    return (-0.5 * (values / scale) ** 2 - np.log(scale) - 0.5 * np.log(2 * np.pi)).sum()


def _national_model(generate=None):
    data = prepare_data(
        pl.DataFrame({"time": [10.0, 11.0, 13.0, 15.0], "sales": [0.4, 1.0, 1.4, 0.7]}),
        time="time",
        outcome="sales",
    )

    def log_density(outcome, annual, promotion, annual_coefficients, promotion_coefficients, intercept, sigma):
        mean = intercept + annual + promotion
        target = normal(outcome, mean, sigma) + normal(intercept, 0.0, 2.0)
        target += normal(annual_coefficients, 0.0, 1.0)
        target += normal(promotion_coefficients, 0.0, 0.6)
        return target

    def transformed(time, annual_coefficients, promotion_coefficients):
        return {
            "annual": fourier_features(time, period=8.0, order=1) @ annual_coefficients,
            "promotion": fourier_features(time, period=12.0, order=2) @ promotion_coefficients,
        }

    model = Model(
        parameters={
            "intercept": Real(),
            "sigma": Positive(),
            "annual_coefficients": Real(shape=(2,)),
            "promotion_coefficients": Real(shape=(4,)),
        },
        log_density=log_density,
        generated_quantities=generate,
        data=data,
        transformed_parameters=transformed,
    )
    position = {
        "annual_coefficients": jnp.array([0.3, -0.2]),
        "promotion_coefficients": jnp.array([0.1, -0.3, 0.2, 0.4]),
        "intercept": jnp.array(0.25),
        "sigma": jnp.log(jnp.array(0.7)),
    }
    return model, data, position


def test_explicit_priors_and_positive_jacobian_are_counted_exactly_once():
    model, data, position = _national_model()
    annual, promotion = _features([0, 1, 3, 5], 8, 1), _features([0, 1, 3, 5], 12, 2)
    outcome = np.asarray(data.arrays["outcome"], dtype=np.float64)

    def reference(values):
        scale = np.exp(values["sigma"])
        residual = (
            outcome
            - values["intercept"]
            - annual @ values["annual_coefficients"]
            - promotion @ values["promotion_coefficients"]
        )
        return (
            _normal(residual, scale)
            + _normal(values["intercept"], 2.0)
            + _normal(values["annual_coefficients"])
            + _normal(values["promotion_coefficients"], 0.6)
            + values["sigma"]
        )

    values = jax.tree.map(lambda value: np.asarray(value, dtype=np.float64), position)
    value, gradient = jax.jit(jax.value_and_grad(model.log_density))(position, model.data)
    scale = np.exp(values["sigma"])
    residual = (
        outcome
        - values["intercept"]
        - annual @ values["annual_coefficients"]
        - promotion @ values["promotion_coefficients"]
    )
    expected_gradient = {
        "intercept": residual.sum() / scale**2 - values["intercept"] / 4,
        "sigma": -len(outcome) + np.sum(residual**2) / scale**2 + 1,
        "annual_coefficients": annual.T @ residual / scale**2 - values["annual_coefficients"],
        "promotion_coefficients": promotion.T @ residual / scale**2 - values["promotion_coefficients"] / 0.6**2,
    }
    np.testing.assert_allclose(value, reference(values), rtol=4e-6, atol=3e-6)
    for name in position:
        np.testing.assert_allclose(gradient[name], expected_gradient[name], rtol=5e-6, atol=3e-6)
    draws = jax.tree.map(lambda value: jnp.stack((value, value + 0.1)), position)
    actual = jax.jit(jax.vmap(model.log_density, in_axes=(0, None)))(draws, model.data)
    expected = [
        reference({name: np.asarray(value[index], dtype=np.float64) for name, value in draws.items()})
        for index in range(2)
    ]
    np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=3e-6)


@pytest.mark.parametrize("with_draw", [False, True])
def test_generation_receives_only_requested_effects_data_and_parameters(with_draw):
    def subset(key, intercept, outcome, promotion, annual):
        return {"mean": intercept + annual + promotion, "observed": outcome}

    def sampled(key, *, sigma, annual, intercept, promotion):
        mean = intercept + annual + promotion
        return {"mean": mean, "draw": normal_rng(key, mean, sigma)}

    model, data, position = _national_model(sampled if with_draw else subset)
    constrained = model.constrain(position)
    key = jax.random.key(17)
    result = jax.jit(model.generate_quantities)(key, constrained, model.data)
    expected = (
        float(position["intercept"])
        + _features([0, 1, 3, 5], 8, 1) @ np.asarray(position["annual_coefficients"])
        + _features([0, 1, 3, 5], 12, 2) @ np.asarray(position["promotion_coefficients"])
    )

    np.testing.assert_allclose(result["mean"], expected, rtol=4e-6, atol=2e-6)
    if with_draw:
        noise = np.asarray(jax.random.normal(key, (4,), dtype=constrained["sigma"].dtype))
        np.testing.assert_allclose(result["draw"], expected + float(constrained["sigma"]) * noise, rtol=4e-6, atol=2e-6)
    else:
        np.testing.assert_array_equal(result["observed"], data.arrays["outcome"].astype(result["observed"].dtype))


@pytest.mark.parametrize("group_specific_coefficients", [False, True])
def test_grouped_composition_preserves_effect_shapes_and_counts_shared_priors_once(group_specific_coefficients):
    data = prepare_data(
        pl.DataFrame(
            {
                "date": ["2026-01-01", "2026-01-03", "2026-01-06"] * 2,
                "region": ["west"] * 3 + ["east"] * 3,
                "sales": [0.3, 0.7, 1.1, 0.5, 0.9, 1.3],
            }
        ),
        time="date",
        groups=["region"],
        outcome="sales",
        frequency=None,
    )

    def log_density(outcome, seasonality, seasonality_coefficients):
        return normal(outcome, seasonality, 1.0) + normal(seasonality_coefficients, 0.0, 1.0)

    def generate(key, seasonality):
        return {"seasonality": seasonality}

    def transformed(time, seasonality_coefficients):
        seasonal = fourier_features(time, period=7.0, order=1) @ seasonality_coefficients
        if not group_specific_coefficients:
            seasonal = jnp.broadcast_to(seasonal[:, None], (time.shape[0], 2))
        return {"seasonality": seasonal}

    model = Model(
        parameters={"seasonality_coefficients": Real(shape=(2, 2) if group_specific_coefficients else (2,))},
        log_density=log_density,
        generated_quantities=generate,
        data=data,
        transformed_parameters=transformed,
    )
    coefficients = jnp.array([[0.3, -0.2], [0.7, 1.1]]) if group_specific_coefficients else jnp.array([0.3, 0.7])
    position = {"seasonality_coefficients": coefficients}
    features = _features([0, 2, 5], 7, 1)
    expected = features @ np.asarray(coefficients, dtype=np.float64)
    if not group_specific_coefficients:
        expected = np.broadcast_to(expected[:, None], (3, 2))
    residual = np.asarray(data.arrays["outcome"], dtype=np.float64) - expected
    expected_gradient = features.T @ (residual if group_specific_coefficients else residual.sum(axis=1))
    expected_gradient -= np.asarray(coefficients)

    assert model.parameters["seasonality_coefficients"].shape == ((2, 2) if group_specific_coefficients else (2,))
    value, gradient = jax.jit(jax.value_and_grad(model.log_density))(position, model.data)
    generated = jax.jit(model.generate_quantities)(jax.random.key(0), model.constrain(position), model.data)
    assert generated["seasonality"].shape == (3, 2)
    np.testing.assert_allclose(generated["seasonality"], expected, rtol=4e-6, atol=2e-6)
    np.testing.assert_allclose(value, _normal(residual) + _normal(coefficients), rtol=4e-6, atol=2e-6)
    np.testing.assert_allclose(gradient["seasonality_coefficients"], expected_gradient, rtol=5e-6, atol=3e-6)


def test_all_declared_parameters_participate_in_initialization_and_transforms():
    model, _, position = _national_model()
    initialized = jax.jit(model.initialize_random)(jax.random.key(3))
    assert list(model.parameters) == ["annual_coefficients", "intercept", "promotion_coefficients", "sigma"]
    assert set(initialized) == set(position)
    assert all(isinstance(model.parameters[name], Real) for name in ("annual_coefficients", "promotion_coefficients"))
    for name, parameter in model.parameters.items():
        assert initialized[name].shape == parameter.position_shape
        assert np.isfinite(initialized[name]).all()
    round_trip = model.unconstrain(model.constrain(position))
    for name in position:
        np.testing.assert_allclose(round_trip[name], position[name], rtol=2e-6, atol=2e-6)


def test_complete_parameter_names_and_shapes_are_required_even_for_subset_generation():
    model, _, position = _national_model(lambda key, annual: {"mean": annual})
    missing = {name: value for name, value in position.items() if name != "promotion_coefficients"}
    extra = {**position, "unexpected": jnp.array(0.0)}
    malformed = {**position, "annual_coefficients": jnp.zeros(3)}
    for values in (missing, extra, malformed):
        for operation in (
            lambda values: model.constrain(values),
            lambda values: model.log_density(values, model.data),
            lambda values: model.generate_quantities(jax.random.key(0), values, model.data),
        ):
            with pytest.raises(ValueError):
                operation(values)


def test_prepared_models_bind_inputs_by_name_and_raw_models_keep_data_callbacks():
    data = prepare_data(pl.DataFrame({"time": [0, 1], "sales": [0.3, 0.7]}), time="time", outcome="sales")

    def composed(location, outcome):
        return normal(outcome, location, 1.0)

    def legacy(data, location):
        return normal(data["outcome"], location, 1.0)

    position = {"location": jnp.array(0.2)}
    model = Model(parameters={"location": Real()}, log_density=composed, data=data)
    old_model = Model(parameters={"location": Real()}, log_density=legacy)
    assert set(model.parameters) == {"location"}
    actual = jax.jit(model.log_density)(position, model.data)
    expected = old_model.log_density(position, data._to_jax())
    np.testing.assert_allclose(actual, expected, rtol=2e-6)
    np.testing.assert_allclose(model.log_prob(position), expected, rtol=2e-6)


@pytest.mark.parametrize("value", [None, [], (), [object()]])
def test_model_has_no_component_assembly_argument(value):
    with pytest.raises(TypeError, match="components"):
        Model(parameters={}, log_density=lambda data: jnp.array(0.0), components=value)


def test_model_snapshots_prepared_arrays_and_parameter_declarations():
    data = prepare_data(pl.DataFrame({"time": [0, 1], "sales": [0.3, 0.7]}), time="time", outcome="sales")
    parameters = {"location": Real(), "coefficients": Real(shape=(2,))}

    def transformed(time, coefficients):
        return {"seasonality": fourier_features(time, period=7.0, order=1) @ coefficients}

    def log_density(outcome, location, seasonality, coefficients):
        return normal(outcome, location + seasonality, 1.0) + normal(coefficients, 0.0, 1.0)

    model = Model(parameters=parameters, log_density=log_density, data=data, transformed_parameters=transformed)
    position = {"location": jnp.array(0.2), "coefficients": jnp.array([0.3, -0.7])}
    expected = model.log_density(position, model.data)
    data.arrays["outcome"][:] = 99
    parameters.clear()
    returned_parameters = model.parameters
    returned_parameters.clear()

    assert set(model.parameters) == {"location", "coefficients"}
    np.testing.assert_allclose(model.log_density(position, model.data), expected, rtol=2e-6)
    np.testing.assert_allclose(jax.jit(model.log_density)(position, model.data), expected, rtol=2e-6)


def test_model_requires_prepared_data_in_constructor():
    for invalid_data in ({"outcome": jnp.ones(2)}, pl.DataFrame({"time": [0]})):
        with pytest.raises(TypeError):
            Model(parameters={}, log_density=lambda outcome: jnp.sum(outcome), data=invalid_data)


def test_prepared_density_rejects_legacy_data_effects_callbacks_with_guidance():
    _, data, _ = _national_model()
    bad_densities = (
        lambda data, location: jnp.array(0.0),
        lambda data, *, effects, location: jnp.array(0.0),
        lambda data, effects: jnp.array(0.0),
        lambda data, effects, location, seasonality: jnp.array(0.0),
    )
    for callback in bad_densities:
        with pytest.raises(TypeError, match=r"no longer receives data or effects.*Request individual inputs by name"):
            Model(
                parameters={"location": Real()},
                log_density=callback,
                data=data,
            )


def test_prepared_generation_rejects_legacy_data_effects_callbacks_with_guidance():
    _, data, _ = _national_model()
    for callback in (lambda key, data, location: {}, lambda key, data, effects, seasonality: {}):
        with pytest.raises(TypeError, match=r"no longer receives data or effects.*Request individual inputs by name"):
            Model(
                parameters={"location": Real()},
                log_density=lambda location: normal(location, 0.0, 1.0),
                generated_quantities=callback,
                data=data,
            )


def test_callbacks_validate_requested_parameter_names():
    _, data, _ = _national_model()
    with pytest.raises(ValueError, match="seasonality"):
        Model(
            parameters={"location": Real()},
            log_density=lambda *, seasonality: jnp.sum(seasonality),
            data=data,
        )


def test_model_rejects_an_invalid_integer_callback_density():
    _, data, _ = _national_model()
    model = Model(parameters={}, log_density=lambda: jnp.array(1), data=data)

    with pytest.raises(TypeError):
        model.log_density({}, model.data)


def test_runtime_inputs_reject_bundles_owned_by_another_model():
    model, data, position = _national_model(lambda key, annual: {"effect": annual})
    other, _, _ = _national_model()
    constrained = model.constrain(position)
    for supplied, error in ((data, TypeError), (data._to_jax(), TypeError), (other.data, ValueError)):
        with pytest.raises(error):
            model.log_density(position, supplied)
        with pytest.raises(error):
            model.generate_quantities(jax.random.key(0), constrained, supplied)


def test_generation_skips_density_and_accepts_a_positional_only_random_key():
    data = prepare_data(pl.DataFrame({"time": [10, 11], "sales": [0.3, 0.7]}), time="time", outcome="sales")

    def log_density(outcome, seasonality, seasonality_coefficients):
        raise AssertionError("Generation must not evaluate the density or its priors")

    def generate(rng, /, seasonality):
        return {"effect": seasonality}

    def transformed(time, seasonality_coefficients):
        return {"seasonality": fourier_features(time, period=7.0, order=1) @ seasonality_coefficients}

    model = Model(
        parameters={"seasonality_coefficients": Real(shape=(2,))},
        log_density=log_density,
        generated_quantities=generate,
        data=data,
        transformed_parameters=transformed,
    )
    coefficients = jnp.array([0.3, -0.7])
    constrained = model.constrain({"seasonality_coefficients": coefficients})
    result = jax.jit(model.generate_quantities)(jax.random.key(0), constrained, model.data)

    np.testing.assert_allclose(
        result["effect"], _features([0, 1], 7, 1) @ np.asarray(coefficients), rtol=3e-6, atol=2e-6
    )


def _prediction_data(times, *, reverse=False, outcome=True):
    groups = ("east", "west") if reverse else ("west", "east")
    rows = []
    for time in times:
        for group in groups:
            index = int(group == "east")
            rows.append(
                {
                    "time": time,
                    "region": group,
                    "video": 10 * time + index,
                    "search": 2 * time + 3 * index,
                    "video_cost": time + 0.1 * index,
                    "search_cost": 0.4 * time + 0.6 * index,
                    "temperature": time + 4 * index,
                    "price": 2 * time - index,
                    "residents": 100 + 100 * index,
                    "sales": 0.2 * time + index,
                }
            )
    media, spend, controls = ["video", "search"], ["video_cost", "search_cost"], ["temperature", "price"]
    if reverse:
        media, spend, controls = media[::-1], spend[::-1], controls[::-1]
    return prepare_data(
        pl.DataFrame(rows),
        time="time",
        groups=["region"],
        outcome="sales" if outcome else None,
        media=media,
        spend=spend,
        controls=controls,
        population="residents",
        channels=media,
    )


@pytest.fixture
def prediction_model():
    training = _prediction_data((10, 11))

    def mean(seasonality, media, spend, controls, population, media_beta, spend_beta, control_beta, population_beta):
        return (
            seasonality
            + jnp.sum(media * media_beta, axis=-1)
            + jnp.sum(spend * spend_beta, axis=-1)
            + jnp.sum(controls * control_beta, axis=-1)
            + population * population_beta
        )

    def density(
        outcome,
        seasonality,
        seasonality_coefficients,
        media,
        spend,
        controls,
        population,
        media_beta,
        spend_beta,
        control_beta,
        population_beta,
    ):
        expected = mean(
            seasonality, media, spend, controls, population, media_beta, spend_beta, control_beta, population_beta
        )
        return normal(outcome, expected, 1.0) + normal(seasonality_coefficients, 0.0, 1.0)

    def generate(
        key, seasonality, media, spend, controls, population, media_beta, spend_beta, control_beta, population_beta
    ):
        expected = mean(
            seasonality, media, spend, controls, population, media_beta, spend_beta, control_beta, population_beta
        )
        return {"mean": expected, "seasonality": seasonality}

    model = Model(
        parameters={
            "seasonality_coefficients": Real(shape=(2, 2)),
            "media_beta": Real(shape=(2, 2)),
            "spend_beta": Real(shape=(2, 2)),
            "control_beta": Real(shape=(2, 2)),
            "population_beta": Real(shape=(2,)),
        },
        log_density=density,
        generated_quantities=generate,
        data=training,
        transformed_parameters=lambda time, seasonality_coefficients: {
            "seasonality": fourier_features(time, period=7.0, order=1) @ seasonality_coefficients,
        },
    )
    coefficients = {
        "media_beta": [[0.02, -0.01], [0.03, 0.015]],
        "spend_beta": [[0.01, 0.02], [-0.015, 0.025]],
        "control_beta": [[0.1, -0.05], [0.07, 0.03]],
        "population_beta": [0.001, -0.002],
        "seasonality_coefficients": [[0.3, -0.2], [0.7, 1.1]],
    }
    return model, training, {name: jnp.asarray(value) for name, value in coefficients.items()}


def _prediction_reference(times, coefficients):
    time, group = np.asarray(times, dtype=np.float64)[:, None], np.arange(2)[None, :]
    media = np.stack((10 * time + group, 2 * time + 3 * group), axis=-1)
    spend = np.stack((time + 0.1 * group, 0.4 * time + 0.6 * group), axis=-1)
    controls = np.stack((time + 4 * group, 2 * time - group), axis=-1)
    coefficients = {name: np.asarray(value, dtype=np.float64) for name, value in coefficients.items()}
    effect = _features(np.asarray(times) - 10, 7, 1) @ coefficients["seasonality_coefficients"]
    mean = (
        effect
        + (media * coefficients["media_beta"]).sum(axis=-1)
        + (spend * coefficients["spend_beta"]).sum(axis=-1)
        + (controls * coefficients["control_beta"]).sum(axis=-1)
        + np.array([100, 200]) * coefficients["population_beta"]
    )
    return mean, effect


def test_prediction_aligns_all_inputs_and_retains_training_phase_across_calls(prediction_model):
    model, _, coefficients = prediction_model
    generate = jax.jit(model.generate_quantities)
    for times in ((12, 13), (15, 17)):
        future = _prediction_data(times, reverse=True, outcome=False)
        inputs = model.prepare_data(future)
        actual = generate(jax.random.key(0), coefficients, inputs)
        expected_mean, expected_effect = _prediction_reference(times, coefficients)
        assert "outcome" not in future.arrays
        assert future.group_values == (("east",), ("west",))
        assert future.columns["media"] == ("search", "video")
        np.testing.assert_allclose(actual["mean"], expected_mean, rtol=4e-6, atol=3e-6)
        np.testing.assert_allclose(actual["seasonality"], expected_effect, rtol=4e-6, atol=3e-6)

    observed = model.prepare_data(_prediction_data((12, 13), reverse=True))
    expected_mean, _ = _prediction_reference((12, 13), coefficients)
    expected_outcome = np.array([[2.4, 3.4], [2.6, 3.6]])
    expected_density = _normal(expected_outcome - expected_mean) + _normal(coefficients["seasonality_coefficients"])
    np.testing.assert_allclose(
        jax.jit(model.log_density)(coefficients, observed), expected_density, rtol=5e-6, atol=3e-6
    )


def test_prediction_supports_jitted_posterior_vmap(prediction_model):
    model, _, coefficients = prediction_model
    inputs = model.prepare_data(_prediction_data((12, 13), reverse=True, outcome=False))
    draws = jax.tree.map(lambda value: jnp.stack((value, value + 0.03)), coefficients)
    generated = jax.jit(jax.vmap(model.generate_quantities, in_axes=(0, 0, None)))(
        jax.random.split(jax.random.key(1), 2), draws, inputs
    )

    assert generated["mean"].shape == (2, 2, 2)
    for index in range(2):
        expected, _ = _prediction_reference((12, 13), {name: value[index] for name, value in draws.items()})
        np.testing.assert_allclose(generated["mean"][index], expected, rtol=4e-6, atol=3e-6)


def test_prediction_uses_training_layout_snapshot_and_copies_future_inputs(prediction_model):
    model, training, coefficients = prediction_model
    training.arrays["media"][:] = 999
    training.arrays.clear()
    training.columns.clear()
    future = _prediction_data((12, 13), reverse=True, outcome=False)
    inputs = model.prepare_data(future)
    future.arrays["media"][:] = 999
    future.arrays["population"][:] = 999
    future.arrays.clear()
    future.columns.clear()

    expected, _ = _prediction_reference((12, 13), coefficients)
    actual = jax.jit(model.generate_quantities)(jax.random.key(0), coefficients, inputs)
    np.testing.assert_allclose(actual["mean"], expected, rtol=4e-6, atol=3e-6)


def test_prediction_rejects_new_roles_columns_groups_and_channel_assignments(prediction_model):
    model, _, _ = prediction_model
    future = _prediction_data((12, 13), outcome=False)
    invalid = (
        replace(future, columns={**future.columns, "media": ("new_video", "search")}),
        replace(future, group_values=(("west",), ("central",))),
        replace(future, group_values=(("west",),)),
        replace(future, channels=("search", "video")),
        replace(future, group_columns=("country",)),
        replace(future, time_column="new_time"),
        replace(
            future,
            arrays={**future.arrays, "treatments": np.ones((2, 2, 1))},
            columns={**future.columns, "treatments": ("promotion",)},
        ),
    )
    for data in invalid:
        with pytest.raises(ValueError):
            model.prepare_data(data)


def test_prepared_models_prepare_partial_prediction_roles_and_validate_data():
    training = _prediction_data((10, 11))
    model = Model(
        parameters={},
        log_density=lambda: jnp.array(0.0),
        generated_quantities=lambda key, population: {"population": population},
        data=training,
    )
    future = prepare_data(
        pl.DataFrame({"time": [12, 12], "region": ["east", "west"], "residents": [300, 150]}),
        time="time",
        groups=["region"],
        population="residents",
    )
    generated = jax.jit(model.generate_quantities)(jax.random.key(0), {}, model.prepare_data(future))
    np.testing.assert_array_equal(generated["population"], [150, 300])
    with pytest.raises(ValueError):
        model.prepare_data(replace(future, time_column="new_time"))
    for wrong in ({"population": [150, 300]}, None):
        with pytest.raises(TypeError):
            model.prepare_data(wrong)
    legacy = Model(parameters={}, log_density=lambda data: jnp.array(0.0))
    with pytest.raises(RuntimeError):
        legacy.prepare_data(future)


def test_outcome_only_seasonal_model_forecasts_from_calendar_labels_alone():
    training = prepare_data(
        pl.DataFrame({"time": ["2026-01-01", "2026-01-03"], "sales": [0.3, 0.7]}), time="time", outcome="sales"
    )
    model = Model(
        parameters={"seasonality_coefficients": Real(shape=(2,))},
        log_density=lambda outcome, seasonality: normal(outcome, seasonality, 1.0),
        generated_quantities=lambda key, seasonality: {"effect": seasonality},
        data=training,
        transformed_parameters=lambda time, seasonality_coefficients: {
            "seasonality": fourier_features(time, period=7.0, order=1) @ seasonality_coefficients,
        },
    )
    future = prepare_data(pl.DataFrame({"time": ["2026-01-05", "2026-01-08"]}), time="time")
    coefficients = jnp.array([0.3, -0.7])
    generated = jax.jit(model.generate_quantities)(
        jax.random.key(0), {"seasonality_coefficients": coefficients}, model.prepare_data(future)
    )

    assert future.arrays == {}
    np.testing.assert_allclose(
        generated["effect"], _features([4, 7], 7, 1) @ np.asarray(coefficients), rtol=4e-6, atol=2e-6
    )


def test_prediction_retains_training_float_precision_when_global_precision_changes():
    training = prepare_data(pl.DataFrame({"time": [10, 11], "sales": [0.3, 0.7]}), time="time", outcome="sales")
    with jax.enable_x64(False):
        model = Model(
            parameters={"seasonality_coefficients": Real(shape=(2,))},
            log_density=lambda outcome, seasonality: normal(outcome, seasonality, 1.0),
            generated_quantities=lambda key, seasonality, outcome: {"effect": seasonality, "observed": outcome},
            data=training,
            transformed_parameters=lambda time, seasonality_coefficients: {
                "seasonality": fourier_features(time, period=7.0, order=1) @ seasonality_coefficients,
            },
        )
        coefficients = jnp.array([0.3, -0.7])
    future = prepare_data(pl.DataFrame({"time": [12, 13], "sales": [0.5, 0.9]}), time="time", outcome="sales")
    with jax.enable_x64(True):
        inputs = model.prepare_data(future)
        generated = jax.jit(model.generate_quantities)(
            jax.random.key(0), {"seasonality_coefficients": coefficients}, inputs
        )

    assert generated["effect"].dtype == generated["observed"].dtype == jnp.float32
    np.testing.assert_allclose(
        generated["effect"], _features([2, 3], 7, 1) @ np.asarray(coefficients), rtol=4e-6, atol=2e-6
    )
    np.testing.assert_array_equal(generated["observed"], np.array([0.5, 0.9], dtype=np.float32))


@pytest.mark.parametrize("frequency", ["weekly", None])
def test_model_prepares_dataframe_using_saved_calendar_configuration(frequency):
    frame = pl.DataFrame({"week": ["2026-01-05", "2026-01-12", "2026-01-19"], "sales": [10.0, 20.0, 30.0]})
    model = Model(
        parameters={},
        log_density=lambda outcome: jnp.sum(outcome),
        data=prepare_data(frame, time="week", outcome="sales", frequency=frequency),
    )
    short = pl.DataFrame({"week": ["2026-01-26"], "sales": [40.0]})
    actual = model.prepare_data(short)
    expected = model.prepare_data(prepare_data(short, time="week", outcome="sales", frequency=frequency))
    np.testing.assert_array_equal(actual.values["outcome"], expected.values["outcome"])

    gapped = pl.DataFrame({"week": ["2026-01-26", "2026-02-09"], "sales": [40.0, 50.0]})
    offset = pl.DataFrame({"week": ["2026-01-27", "2026-02-03"], "sales": [40.0, 50.0]})
    if frequency is None:
        np.testing.assert_array_equal(model.prepare_data(gapped).values["outcome"], [40.0, 50.0])
        np.testing.assert_array_equal(model.prepare_data(offset).values["outcome"], [40.0, 50.0])
    else:
        for scenario in (gapped, prepare_data(gapped, time="week", outcome="sales")):
            with pytest.raises(ValueError, match=r"skips 2026-02-02 .*missing periods"):
                model.prepare_data(scenario)
        with pytest.raises(ValueError, match="Scenario dates must follow the training calendar"):
            model.prepare_data(offset)


def _calendar_model(data):
    return Model(parameters={}, log_density=lambda outcome: jnp.sum(outcome), data=data)


def test_month_end_scenarios_follow_the_training_calendar_instead_of_their_own_first_period():
    training = prepare_data(
        pl.DataFrame({"month": ["2026-01-30", "2026-02-28", "2026-03-30"], "sales": [10.0, 20.0, 30.0]}),
        time="month",
        outcome="sales",
    )
    assert training.frequency == "monthly"
    model = _calendar_model(training)

    later = pl.DataFrame({"month": ["2026-02-28", "2026-03-30"], "sales": [20.0, 30.0]})
    np.testing.assert_array_equal(model.prepare_data(later).values["outcome"], [20.0, 30.0])
    prepared = prepare_data(later, time="month", outcome="sales")
    np.testing.assert_array_equal(model.prepare_data(prepared).values["outcome"], [20.0, 30.0])

    shifted = pl.DataFrame({"month": ["2026-02-27", "2026-03-30"], "sales": [20.0, 30.0]})
    for scenario in (shifted, prepare_data(shifted, time="month", outcome="sales")):
        with pytest.raises(ValueError, match=r"2026-02-27 .*nearest period is 2026-02-28"):
            model.prepare_data(scenario)


def test_weekly_models_reject_scenario_dates_that_leave_the_training_grid():
    training = prepare_data(
        pl.DataFrame({"week": ["2026-01-05", "2026-01-12", "2026-01-19"], "sales": [10.0, 20.0, 30.0]}),
        time="week",
        outcome="sales",
    )
    assert training.frequency == "weekly"
    model = _calendar_model(training)

    daily = pl.DataFrame({"week": ["2026-01-26", "2026-01-27"], "sales": [40.0, 50.0]})
    assert prepare_data(daily, time="week", outcome="sales").frequency is None
    for scenario in (daily, prepare_data(daily, time="week", outcome="sales")):
        with pytest.raises(ValueError, match=r"2026-01-27 .*Scenario dates must follow the training calendar"):
            model.prepare_data(scenario)

    later = pl.DataFrame({"week": ["2026-03-02", "2026-03-09", "2026-03-16"], "sales": [40.0, 50.0, 60.0]})
    np.testing.assert_array_equal(model.prepare_data(later).values["outcome"], [40.0, 50.0, 60.0])
    prepared = prepare_data(later, time="week", outcome="sales")
    assert prepared.frequency == "weekly"
    np.testing.assert_array_equal(model.prepare_data(prepared).values["outcome"], [40.0, 50.0, 60.0])

    shifted = pl.DataFrame({"week": ["2026-03-03", "2026-03-10", "2026-03-17"], "sales": [40.0, 50.0, 60.0]})
    for scenario in (shifted, prepare_data(shifted, time="week", outcome="sales")):
        with pytest.raises(ValueError, match=r"2026-03-03 .*nearest period is 2026-03-02"):
            model.prepare_data(scenario)


def test_scenario_media_history_follows_the_training_calendar():
    frame = pl.DataFrame(
        {"week": ["2026-01-05", "2026-01-12", "2026-01-19"], "video": [1.0, 2.0, 3.0], "sales": [10.0, 20.0, 30.0]}
    )
    history = pl.DataFrame({"week": ["2025-12-29"], "video": [0.5]})
    training = prepare_data(frame, time="week", outcome="sales", media=["video"], media_history=history)
    assert training.frequency == "weekly"
    model = _calendar_model(training)

    future = pl.DataFrame({"week": ["2026-02-02"], "video": [4.0], "sales": [40.0]})
    selection = {"time": "week", "outcome": "sales", "media": ["video"]}
    on_grid = prepare_data(future, media_history=pl.DataFrame({"week": ["2026-01-26"], "video": [3.5]}), **selection)
    np.testing.assert_array_equal(model.prepare_data(on_grid).values["outcome"], [40.0])

    off_grid = prepare_data(future, media_history=pl.DataFrame({"week": ["2026-01-27"], "video": [3.5]}), **selection)
    with pytest.raises(ValueError, match=r"2026-01-27 .*Scenario dates must follow the training calendar"):
        model.prepare_data(off_grid)


def test_integer_period_scenarios_stay_free_of_calendar_checks():
    training = prepare_data(
        pl.DataFrame({"time": [1, 2, 3], "sales": [10.0, 20.0, 30.0]}), time="time", outcome="sales"
    )
    assert training.frequency is None
    model = _calendar_model(training)

    scenario = pl.DataFrame({"time": [9, 17], "sales": [40.0, 50.0]})
    np.testing.assert_array_equal(model.prepare_data(scenario).values["outcome"], [40.0, 50.0])
    prepared = prepare_data(scenario, time="time", outcome="sales")
    np.testing.assert_array_equal(model.prepare_data(prepared).values["outcome"], [40.0, 50.0])


def _weekly_effect_model(declaration, **options):
    frame = pl.DataFrame({"week": [0, 1, 2, 3], "sales": [10.0, 20.0, 30.0, 40.0]})
    training = prepare_data(frame, time="week", outcome="sales")
    return Model(
        parameters={"weekly_effect": declaration},
        log_density=lambda outcome, weekly_effect: normal(outcome, weekly_effect, 1.0),
        data=training,
        **options,
    )


@pytest.mark.parametrize("weeks", [[10, 11, 12, 13], [0, 1, 2, 3, 4], [2, 3]], ids=["shifted", "longer", "subset"])
@pytest.mark.parametrize("labeled", ["declaration", "model"])
def test_scenarios_must_keep_the_training_periods_of_parameters_declared_over_time(labeled, weeks):
    if labeled == "declaration":
        model = _weekly_effect_model(Real(dims="time"))
    else:
        model = _weekly_effect_model(Real((4,)), dims={"weekly_effect": "time"})
    scenario = pl.DataFrame({"week": weeks, "sales": [50.0] * len(weeks)})

    for supplied in (scenario, prepare_data(scenario, time="week", outcome="sales")):
        with pytest.raises(ValueError, match=r"\['weekly_effect'\] are declared over 'time'.*training periods"):
            model.prepare_data(supplied)


def test_scenarios_on_the_training_periods_keep_parameters_declared_over_time():
    model = _weekly_effect_model(Real(dims="time"))
    scenario = pl.DataFrame({"week": [3, 2, 1, 0], "sales": [80.0, 70.0, 60.0, 50.0]})

    prepared = model.prepare_data(scenario)

    np.testing.assert_array_equal(prepared.values["outcome"], [50.0, 60.0, 70.0, 80.0])


def test_scenarios_must_keep_the_training_history_of_parameters_declared_over_media_time():
    frame = pl.DataFrame({"week": [1, 2, 3], "video": [2.0, 3.0, 4.0], "sales": [20.0, 30.0, 40.0]})
    history = pl.DataFrame({"week": [0], "video": [1.0]})
    selection = {"time": "week", "outcome": "sales", "media": ["video"]}
    training = prepare_data(frame, media_history=history, **selection)
    model = Model(
        parameters={"exposure_effect": Real(dims="media_time")},
        log_density=lambda outcome, media, exposure_effect: normal(
            outcome, jnp.sum(media[:, 0] * exposure_effect), 1.0
        ),
        data=training,
    )

    with pytest.raises(ValueError, match=r"\['exposure_effect'\] are declared over 'media_time'"):
        model.prepare_data(prepare_data(frame, **selection))

    same_periods = model.prepare_data(prepare_data(frame, media_history=history, **selection))
    np.testing.assert_array_equal(same_periods.values["media"][:, 0], [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize("kind", ["lazy", "series", "mapping"])
def test_model_dataframe_preparation_rejects_non_eager_tables(kind):
    model, _, _ = _national_model()
    source = pl.DataFrame({"time": [10, 11], "sales": [0.3, 0.7]})
    value = {"lazy": source.lazy(), "series": source["sales"], "mapping": source.to_dict(as_series=False)}[kind]
    with pytest.raises(TypeError, match="eager dataframe or PreparedData"):
        model.prepare_data(value)
