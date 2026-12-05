"""Score alert episodes against event-log episodes, with a circular-shift chance baseline."""

import numpy as np
import pandas as pd

START, END = pd.Timestamp("2020-01-01"), pd.Timestamp("2025-01-01")
LOOKBACK, LOOKAHEAD = 60, 30  # days

# component stops (strong labels) and warnings (weak labels), by family
STRONG = {1510: "gearbox", 1620: "gearbox", 1815: "gearbox", 1924: "gearbox", 1055: "drivetrain",
          2500: "generator", 2510: "generator", 2810: "generator"}
WEAK = {1700: "gearbox", 1860: "gearbox", 1922: "gearbox", 1050: "drivetrain",
        1810: "thermal overload", 2550: "thermal overload", 2650: "thermal overload",
        2655: "thermal overload", 2674: "thermal overload"}


def event_episodes(events, codes, start=START, end=END, gap_days=14):
    """One episode per run of coded events on a turbine. A new episode begins when an event starts
    more than gap_days whole days after the previous event's start (the gap is floored to whole
    days, so 14 days 23 hours still counts as 14). Events starting in [start, end] are kept."""
    ev = events[events["code"].isin(codes) & events["start"].between(start, end)]
    ev = ev.sort_values(["turbine", "start"])
    ev = ev.assign(family=ev["code"].map(codes))
    out = []
    for t, e in ev.groupby("turbine"):
        new = e["start"].diff().dt.days.fillna(np.inf) > gap_days
        for _, grp in e.groupby(new.cumsum()):
            out.append(dict(turbine=t, start=grp["start"].min(), end=grp["end"].fillna(grp["start"]).max(),
                            events=len(grp), families=", ".join(sorted(grp["family"].unique())),
                            messages="; ".join(sorted(grp["message"].unique())),
                            stop=bool((grp["status"] == "Stop").any())))
    return pd.DataFrame(out)


def match(al, ep, lookback=LOOKBACK, lookahead=LOOKAHEAD):
    """Match alerts to event episodes on the same turbine. Returns (caught, lead, useful) arrays.

    caught (per episode): an alert started in the lookback days before the episode, or during it.
    lead (per episode): days from the first such alert to the episode start, NaN if none.
    useful (per alert): an episode starts between the alert start and lookahead days after its end.
    """
    caught, lead = [], []
    for _, e in ep.iterrows():
        a = al[(al["turbine"] == e["turbine"]) & (al["start"] >= e["start"] - pd.Timedelta(days=lookback))
               & (al["start"] <= e["end"])]
        caught.append(len(a) > 0)
        lead.append((e["start"] - a["start"].min()).days if len(a) else np.nan)
    useful = []
    for _, a in al.iterrows():
        e = ep[(ep["turbine"] == a["turbine"]) & (ep["start"] >= a["start"])
               & (ep["start"] <= a["end"] + pd.Timedelta(days=lookahead))]
        useful.append(len(e) > 0)
    return np.array(caught), np.array(lead), np.array(useful)


def shifted(al, rng, start=START, end=END):
    """Move each turbine's alerts by one random whole-day offset, wrapping their starts around
    [start, end).

    Keeps their number, lengths and spacing but breaks any link to the events. Only the start
    wraps: an alert moved close to end keeps its length and runs past end, so the part beyond end
    can never meet an episode. That shortens the lookahead window of long shifted alerts and pulls
    precision_chance down a little.
    """
    span = (end - start).days
    out = al.copy()
    for t in out["turbine"].unique():
        m = out["turbine"] == t
        off = pd.Timedelta(days=int(rng.integers(span)))
        s = start + ((out.loc[m, "start"] - start + off).dt.days % span).map(lambda d: pd.Timedelta(days=d))
        out.loc[m, "end"] = s + (out.loc[m, "end"] - out.loc[m, "start"])
        out.loc[m, "start"] = s
    return out


def evaluate(al, ep, n_shuffles=500, seed=0, lookback=LOOKBACK, lookahead=LOOKAHEAD, start=START, end=END):
    """Recall, precision and median lead time, each set against the circular-shift chance level.

    p_recall and p_precision are the shares of shuffles that do at least as well as the real alerts
    (ties count), with no +1 correction, so 0 means "below 1 / n_shuffles", not zero.
    """
    caught, lead, useful = match(al, ep, lookback, lookahead)
    rng = np.random.default_rng(seed)
    null = np.array([[m.mean() for m in match(shifted(al, rng, start, end), ep, lookback, lookahead)[::2]]
                     for _ in range(n_shuffles)])
    return dict(alerts=len(al), episodes=len(ep), recall=caught.mean(), recall_chance=null[:, 0].mean(),
                p_recall=(null[:, 0] >= caught.mean()).mean(), precision=useful.mean(),
                precision_chance=null[:, 1].mean(), p_precision=(null[:, 1] >= useful.mean()).mean(),
                median_lead_days=np.nanmedian(lead))
