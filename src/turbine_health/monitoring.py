"""Daily residuals, fleet-relative residuals, EWMA control charts and alert episodes."""

import pandas as pd

TRAIN_END = pd.Timestamp("2020-01-01")
MIN_ROWS = 36  # six hours of valid ten-minute rows before a day counts
LAMBDA = 0.1  # weight of the newest day in the EWMA; an effective memory of about 19 days


def daily(res, target, min_rows=MIN_ROWS):
    """Mean residual per turbine and day (days x turbines), NaN for days with fewer than min_rows.

    Temperatures use every row where the turbine was running; power only the rows the power-curve
    filter kept (columns running and normal in res).
    """
    use = res["normal"] if target == "power" else res["running"]
    r = res.loc[use, ["time", "turbine", target]].dropna()
    g = r.groupby(["turbine", r["time"].dt.floor("D")])[target]
    out = g.mean().where(g.size() >= min_rows)
    return out.unstack(0)


def fleet_relative(day_table, min_turbines=4):
    """Subtract, each day, the median of the turbines that reported; NaN when fewer than
    min_turbines reported."""
    med = day_table.median(axis=1).where(day_table.notna().sum(axis=1) >= min_turbines)
    return day_table.sub(med, axis=0)


def ewma(day_table, alpha=LAMBDA):
    """Exponentially weighted mean per turbine that skips missing days, masked where the day is missing."""
    return day_table.ewm(alpha=alpha, ignore_na=True).mean().where(day_table.notna())


def near_event_days(res):
    """Days x turbines table: True where any row of the day falls in a component-event window."""
    return res.groupby(["turbine", res["time"].dt.floor("D")])["near_component_event"].any().unstack(0)


def limit_sd(chart, near=None, period_end=TRAIN_END):
    """Standard deviation of each turbine's chart before period_end, the scale for its control limit.

    When near (from near_event_days) is given, days within a component-event window are left out.
    """
    c = chart.loc[:period_end - pd.Timedelta(days=1)]
    if near is not None:
        # days (or turbines) missing from near count as healthy
        c = c.where(~near.reindex(index=c.index, columns=c.columns).eq(True))
    return c.std()


def episodes(chart, limit, min_days=3, merge_days=14):
    """Alert episodes: runs of at least min_days charted days beyond +/- limit (a Series by turbine),
    merged when the next run starts within merge_days of the previous one's end. Missing days are
    skipped, so they do not break a run. The peak is the furthest point in the episode's direction;
    days between merged runs can sit on the other side of zero and do not count towards it."""
    out = []
    for t in chart:
        s = chart[t].dropna()
        for sign in (1, -1):
            hit = sign * s > limit[t]
            run_id = (hit != hit.shift()).cumsum()
            runs = [(g.index[0], g.index[-1]) for _, g in s[hit].groupby(run_id[hit]) if len(g) >= min_days]
            merged = []
            for a, b in runs:
                if merged and (a - merged[-1][1]).days <= merge_days:
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))
            for a, b in merged:
                seg = s.loc[a:b]
                out.append(dict(turbine=t, direction="above" if sign > 0 else "below", start=a, end=b,
                                days=(b - a).days + 1, peak=(sign * seg).max() * sign))
    return pd.DataFrame(out)
