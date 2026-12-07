import jax
import numpy as np
import pandas as pd
import pytest
from numpyro import handlers
from numpyro.infer import Predictive

from turbine_health import bayes_curve as bc


def frame(n, turbines=6, seed=0, start="2020-01-01"):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "time": pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, 365 * 144, n) * 10, unit="min"),
        "turbine": rng.integers(1, turbines + 1, n),
        "ws_norm": rng.uniform(2, 18, n),
    })


@pytest.fixture(scope="module")
def prior():
    inputs, _ = bc.model_inputs(frame(200))
    s = Predictive(bc.spline_model, num_samples=100)(jax.random.PRNGKey(0), **inputs)
    return {k: np.asarray(v) for k, v in s.items()}


def test_season_features():
    cs, sn = bc.season_features(pd.to_datetime(["2021-01-01", "2021-07-02"]))
    assert cs[0] == pytest.approx(1, abs=1e-3) and sn[0] == pytest.approx(0.017, abs=1e-3)
    assert cs[1] == pytest.approx(-1, abs=1e-3)


def test_prior_curves_are_monotone_from_zero_to_pmax(prior):
    curve = prior["curve"]
    assert curve.shape == (100, len(bc.KNOTS))
    assert (np.diff(curve, axis=1) >= 0).all()
    assert np.allclose(curve[:, 0], 0)
    assert np.allclose(curve[:, -1], prior["pmax"], rtol=1e-5)


def test_prior_shifts_sum_to_zero(prior):
    assert np.allclose(prior["shift"].sum(axis=1), 0, atol=1e-5)
    assert prior["shift"].std() > 0


def test_numpy_curve_matches_the_model(prior):
    # the centre of the model's Student-t for each row must equal the NumPy prediction
    df = frame(300, seed=1)
    inputs, _ = bc.model_inputs(df)
    for d in (0, 50):
        draw = {k: v[d] for k, v in prior.items() if k not in ("curve", "shift", "obs")}
        model = handlers.seed(handlers.condition(bc.spline_model, data=draw), 0)
        tr = handlers.trace(model).get_trace(**inputs)
        loc = np.asarray(tr["obs"]["fn"].loc) * bc.RATED_KW
        scale = np.asarray(tr["obs"]["fn"].scale)
        ours = bc.expected_power(prior, df)[d]
        assert ours == pytest.approx(loc, abs=1e-2)
        # and the noise scale used for predictive draws
        x = bc._x(bc._thin(prior, None), d, inputs)
        assert np.exp(np.interp(x, bc.SIG_KNOTS, prior["log_sigma"][d])) == pytest.approx(scale, rel=1e-4)


def test_expected_power_by_hand():
    # a straight ramp from 0 at 2 m/s to rated at 16 m/s, turbine 2 shifted by +1 m/s, no season
    k = len(bc.KNOTS)
    s = dict(pmax=np.array([1.0]), curve=np.linspace(0, 1, k)[None], shift=np.array([[-1.0, 1.0]]),
             season_cos=np.zeros(1), season_sin=np.zeros(1))
    df = pd.DataFrame({"time": pd.to_datetime(["2020-03-01"] * 4), "turbine": [1, 2, 2, 1],
                       "ws_norm": [8.0, 8.0, 2.5, 20.0]})
    got = bc.expected_power(s, df)[0]
    # turbine 1 behaves as if the wind were 9 m/s, turbine 2 as if 7 m/s; below 2 m/s 0, above 16 rated
    assert got == pytest.approx(np.array([7 / 14, 5 / 14, 0.0, 1.0]) * bc.RATED_KW)


def test_thin_keeps_even_draws():
    s = {"pmax": np.arange(10.0)}
    assert bc._thin(s, 4)["pmax"].tolist() == [0, 3, 6, 9]
    assert len(bc._thin(s, None)["pmax"]) == 10
    assert len(bc._thin(s, 50)["pmax"]) == 10


@pytest.fixture(scope="module")
def synthetic_fit():
    # data drawn from the model with known turbine shifts; fitted with short chains
    true_shift = np.array([-0.4, 0.1, 0.3])
    df = frame(900, turbines=3, seed=2)
    x = df["ws_norm"].to_numpy() - true_shift[df["turbine"] - 1]
    mu = np.clip((x - 3) / 9, 0, 1) ** 1.5
    rng = np.random.default_rng(3)
    df["power"] = (mu + 0.03 * rng.standard_normal(len(df))) * bc.RATED_KW
    samples, diag = bc.fit(df, n_turbines=3, num_warmup=300, num_samples=300, num_chains=1, seed=4)
    return df, samples, diag, true_shift


def test_fit_recovers_shifts(synthetic_fit):
    df, samples, diag, true_shift = synthetic_fit
    assert diag["divergences"] < 10
    lo, hi = np.percentile(samples["shift"], [2.5, 97.5], axis=0)
    assert ((lo < true_shift) & (true_shift < hi)).all()
    assert np.abs(np.median(samples["shift"], axis=0) - true_shift).max() < 0.1


def test_predictive_interval_covers_new_data(synthetic_fit):
    df, samples, _, true_shift = synthetic_fit
    new = frame(1500, turbines=3, seed=5)
    x = new["ws_norm"].to_numpy() - true_shift[new["turbine"] - 1]
    rng = np.random.default_rng(6)
    y = (np.clip((x - 3) / 9, 0, 1) ** 1.5 + 0.03 * rng.standard_normal(len(new))) * bc.RATED_KW
    p = bc.predict(samples, new, n_draws=200)
    assert list(p.columns) == ["pred", "lo", "hi"]
    assert (p["lo"] <= p["pred"]).all() and (p["pred"] <= p["hi"]).all()
    cover = ((y >= p["lo"]) & (y <= p["hi"])).mean()
    assert 0.85 < cover < 0.95
    assert np.abs(y - p["pred"]).mean() < 0.04 * bc.RATED_KW
