"""Hierarchical Bayesian power curve (notebook 07): one monotone spline for the fleet, shifted along
the wind axis for each turbine, with a seasonal term and Student-t noise whose scale varies with
wind speed.

Fitting needs NumPyro and JAX. Prediction from saved posterior draws is plain NumPy, so a stored
posterior can be applied without JAX. Power is modelled as a fraction of rated power; the
prediction functions return kW.
"""

import time

import numpy as np
import pandas as pd

from .power_curve import RATED_KW

KNOTS = np.arange(2.0, 16.01, 0.5)  # curve knots, m/s
SIG_KNOTS = np.arange(2.0, 16.01, 2.0)  # noise-scale knots, m/s
N_TURBINES = 6


def season_features(times):
    """Cosine and sine of the day of the year, as float32 arrays."""
    doy = pd.DatetimeIndex(times).dayofyear.to_numpy()
    angle = 2 * np.pi * doy / 365.25
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def model_inputs(df, rated_kw=RATED_KW):
    """Model arrays from a frame with time, turbine (numbered from 1) and ws_norm, plus power if
    present. Returns (inputs, y): y is power as a fraction of rated, or None without a power column."""
    cs, sn = season_features(df["time"])
    inputs = dict(v=df["ws_norm"].to_numpy(np.float32), t=df["turbine"].to_numpy() - 1, cs=cs, sn=sn)
    y = (df["power"].to_numpy() / rated_kw).astype(np.float32) if "power" in df else None
    return inputs, y


def spline_model(v, t, cs, sn, p=None, n_turbines=N_TURBINES, knots=KNOTS, sig_knots=SIG_KNOTS):
    """NumPyro model. v: density-normalised wind speed, t: turbine index from 0, cs and sn: season
    features, p: power as a fraction of rated."""
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    knots, sig_knots = jnp.asarray(knots), jnp.asarray(sig_knots)
    pmax = numpyro.sample("pmax", dist.Normal(1, 0.05))
    # the rise between knots is a softmax of a smooth random walk: positive increments that sum
    # to one, so the curve is monotone and ends at pmax, and neighbouring increments are similar
    g0 = numpyro.sample("g0", dist.Normal(0, 2))
    g_sd = numpyro.sample("g_sd", dist.HalfNormal(1.0))
    steps = numpyro.sample("steps", dist.Normal(0, 1).expand([len(knots) - 2]))
    logits = g0 + jnp.concatenate([jnp.zeros(1), jnp.cumsum(g_sd * steps)])
    curve = numpyro.deterministic(
        "curve", pmax * jnp.concatenate([jnp.zeros(1), jnp.cumsum(jax.nn.softmax(logits))]))
    # turbine shifts sum to zero: a shift is a turbine's offset from the fleet; with a free
    # shift for every turbine the fleet curve could slide along the axis to absorb any common one
    sd_shift = numpyro.sample("sd_shift", dist.HalfNormal(0.3))
    z = numpyro.sample("z", dist.ZeroSumNormal(1.0, event_shape=(n_turbines,)))
    shift = numpyro.deterministic("shift", sd_shift * z)
    a = numpyro.sample("season_cos", dist.Normal(0, 0.5))
    b = numpyro.sample("season_sin", dist.Normal(0, 0.5))
    x = v - shift[t] + a * cs + b * sn
    mu = jnp.interp(x, knots, curve, left=0.0, right=pmax)
    log_sig = numpyro.sample("log_sigma", dist.Normal(-3, 1.5).expand([len(sig_knots)]))
    sig = jnp.exp(jnp.interp(x, sig_knots, log_sig))
    nu = numpyro.sample("nu", dist.Gamma(2, 0.1))
    numpyro.sample("obs", dist.StudentT(nu, mu, sig), obs=p)


def fit(df, n_turbines=N_TURBINES, num_warmup=500, num_samples=1000, num_chains=4, seed=0,
        target_accept=0.85, rated_kw=RATED_KW):
    """Fit the spline model by NUTS. df needs time, turbine (from 1), ws_norm and power in kW.

    Chains start at the prior median: NumPyro's default start can put a turbine shift so far out
    that its wind speeds leave the knot range, where the curve is flat and the chain stalls.
    For parallel chains call numpyro.set_host_device_count before JAX starts; otherwise the chains
    run one after another. Returns (samples, diagnostics): samples maps each site to a NumPy array
    of shape (chains x draws, ...).
    """
    import jax
    from numpyro.diagnostics import summary
    from numpyro.infer import MCMC, NUTS, init_to_median

    inputs, y = model_inputs(df, rated_kw)
    t0 = time.time()
    kernel = NUTS(spline_model, target_accept_prob=target_accept,
                  init_strategy=init_to_median(num_samples=15))
    mc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains,
              progress_bar=False)
    mc.run(jax.random.PRNGKey(seed), **inputs, p=y, n_turbines=n_turbines, extra_fields=("diverging",))
    by_chain = {k: np.asarray(v) for k, v in mc.get_samples(group_by_chain=True).items()}
    # "z" lives on the zero-sum subspace and "curve" is a deterministic function of the rest
    stats = summary({k: v for k, v in by_chain.items() if k not in ("z", "curve")}, group_by_chain=True)
    diagnostics = dict(seconds=round(time.time() - t0),
                       divergences=int(np.asarray(mc.get_extra_fields()["diverging"]).sum()),
                       max_r_hat=float(max(np.nanmax(s["r_hat"]) for s in stats.values())),
                       min_ess=float(min(np.nanmin(s["n_eff"]) for s in stats.values())))
    samples = {k: v.reshape(-1, *v.shape[2:]) for k, v in by_chain.items()}
    return samples, diagnostics


def _thin(samples, n_draws):
    n = len(samples["pmax"])
    idx = np.linspace(0, n - 1, min(n_draws, n)).round().astype(int) if n_draws else np.arange(n)
    return {k: np.asarray(v)[idx] for k, v in samples.items()}


def _x(s, d, inputs):
    return inputs["v"] - s["shift"][d][inputs["t"]] + s["season_cos"][d] * inputs["cs"] \
        + s["season_sin"][d] * inputs["sn"]


def expected_power(samples, df, n_draws=None, knots=KNOTS, rated_kw=RATED_KW):
    """Curve value (the centre of the noise) for each draw and row, in kW: shape (draws, rows).
    n_draws thins the posterior evenly; None keeps every draw."""
    s = _thin(samples, n_draws)
    inputs, _ = model_inputs(df, rated_kw)
    out = np.empty((len(s["pmax"]), len(df)))
    for d in range(len(out)):
        out[d] = np.interp(_x(s, d, inputs), knots, s["curve"][d], left=0.0, right=s["pmax"][d])
    return out * rated_kw


def predictive_draws(samples, df, n_draws=400, seed=0, knots=KNOTS, sig_knots=SIG_KNOTS, rated_kw=RATED_KW):
    """Posterior predictive power for each draw and row, in kW: shape (draws, rows)."""
    s = _thin(samples, n_draws)
    inputs, _ = model_inputs(df, rated_kw)
    rng = np.random.default_rng(seed)
    out = np.empty((len(s["pmax"]), len(df)))
    for d in range(len(out)):
        x = _x(s, d, inputs)
        mu = np.interp(x, knots, s["curve"][d], left=0.0, right=s["pmax"][d])
        sig = np.exp(np.interp(x, sig_knots, s["log_sigma"][d]))
        out[d] = mu + sig * rng.standard_t(s["nu"][d], size=len(x))
    return out * rated_kw


def predict(samples, df, n_draws=400, seed=0, level=0.9, rated_kw=RATED_KW):
    """Median prediction and central predictive interval in kW, one row per row of df."""
    sim = predictive_draws(samples, df, n_draws=n_draws, seed=seed, rated_kw=rated_kw)
    lo, med, hi = np.percentile(sim, [50 * (1 - level), 50, 50 * (1 + level)], axis=0)
    return pd.DataFrame({"pred": med, "lo": lo, "hi": hi}, index=df.index)
