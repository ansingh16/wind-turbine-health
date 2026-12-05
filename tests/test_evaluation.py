import numpy as np
import pandas as pd
import pytest

from turbine_health import evaluation as ev

T = pd.Timestamp


def test_event_episodes_groups_by_gap():
    events = pd.DataFrame({
        "turbine": [1, 1, 1, 2, 1, 1],
        "code": [1510, 2500, 1510, 1055, 1510, 9999],
        "status": ["Warning", "Stop", "Warning", "Stop", "Stop", "Stop"],
        "message": ["gear", "gen", "gear", "shaft", "gear", "other"],
        "start": [T("2021-01-01"), T("2021-01-10"), T("2021-02-20"), T("2021-01-05"), T("2019-06-01"),
                  T("2021-01-02")],
        "end": [T("2021-01-01 05:00"), pd.NaT, T("2021-02-21"), T("2021-01-06"), T("2019-06-02"),
                T("2021-01-03")],
    })
    out = ev.event_episodes(events, ev.STRONG)  # 9999 and the 2019 event drop out
    assert len(out) == 3
    first = out.iloc[0]
    assert (first["turbine"], first["start"], first["events"]) == (1, T("2021-01-01"), 2)
    assert first["end"] == T("2021-01-10")  # the point event's start stands in for its end
    assert first["families"] == "gearbox, generator" and first["messages"] == "gear; gen"
    assert first["stop"]
    assert not out.iloc[1]["stop"] and out.iloc[1]["start"] == T("2021-02-20")
    assert out.iloc[2]["turbine"] == 2
    assert len(ev.event_episodes(events, ev.STRONG, gap_days=5)) == 4


def hand_built():
    ep = pd.DataFrame({"turbine": [1, 1, 2],
                       "start": [T("2021-03-01"), T("2021-08-01"), T("2021-06-01")],
                       "end": [T("2021-03-05"), T("2021-08-02"), T("2021-06-03")]})
    al = pd.DataFrame({"turbine": [1, 1, 1, 2],
                       "start": [T("2021-01-15"), T("2021-03-03"), T("2021-05-01"), T("2021-06-10")],
                       "end": [T("2021-02-10"), T("2021-03-04"), T("2021-05-05"), T("2021-06-12")]})
    return al, ep


def test_match_recall_precision_and_lead():
    al, ep = hand_built()
    caught, lead, useful = ev.match(al, ep)
    # episode 1: alerts 45 days before and during it; episode 2: nearest alert 92 days before;
    # episode 3: the turbine 2 alert comes after it
    assert caught.tolist() == [True, False, False]
    assert lead[0] == 45 and np.isnan(lead[1:]).all()
    # only the first alert has an episode starting within 30 days of its end
    assert useful.tolist() == [True, False, False, False]
    caught, _, _ = ev.match(al, ep, lookback=100)
    assert caught.tolist() == [True, True, False]
    _, _, useful = ev.match(al, ep, lookahead=10)
    assert not useful.any()


def test_shifted_keeps_counts_durations_spacing_and_window():
    al = pd.DataFrame({
        "turbine": [1, 1, 1, 2, 2],
        "start": pd.to_datetime(["2020-02-01", "2020-03-01", "2024-12-20", "2021-01-01", "2022-01-01"]),
        "end": pd.to_datetime(["2020-02-05", "2020-03-10", "2024-12-30", "2021-01-03", "2022-01-01"]),
    })
    span = (ev.END - ev.START).days
    for seed in range(5):
        out = ev.shifted(al, np.random.default_rng(seed))
        assert out["turbine"].value_counts().to_dict() == al["turbine"].value_counts().to_dict()
        assert ((out["end"] - out["start"]) == (al["end"] - al["start"])).all()
        assert ((out["start"] >= ev.START) & (out["start"] < ev.END)).all()
        for t in (1, 2):
            m = al["turbine"] == t
            gaps_in = (al.loc[m, "start"] - al.loc[m, "start"].iloc[0]).dt.days % span
            gaps_out = (out.loc[m, "start"] - out.loc[m, "start"].iloc[0]).dt.days % span
            assert gaps_in.tolist() == gaps_out.tolist()
    assert al["start"].iloc[0] == T("2020-02-01")  # input left unchanged


def test_evaluate():
    al, ep = hand_built()
    out = ev.evaluate(al, ep, n_shuffles=50, seed=1)
    assert out["alerts"] == 4 and out["episodes"] == 3
    assert out["recall"] == pytest.approx(1 / 3) and out["precision"] == pytest.approx(1 / 4)
    for k in ("recall_chance", "precision_chance", "p_recall", "p_precision"):
        assert 0 <= out[k] <= 1
    assert out["median_lead_days"] == 45
    assert ev.evaluate(al, ep, n_shuffles=50, seed=1) == out  # seeded, so repeatable


def test_evaluate_beats_chance_when_alerts_precede_every_episode():
    starts = pd.to_datetime(["2020-03-01", "2020-04-20", "2020-11-02", "2021-06-15", "2021-07-30",
                             "2022-02-11", "2022-09-05", "2023-01-20", "2023-05-03", "2024-08-17"])
    ep = pd.DataFrame({"turbine": 1, "start": starts, "end": starts + pd.Timedelta(days=2)})
    al = pd.DataFrame({"turbine": 1, "start": starts - pd.Timedelta(days=10),
                       "end": starts - pd.Timedelta(days=5)})
    out = ev.evaluate(al, ep, n_shuffles=100)
    assert out["recall"] == 1 and out["precision"] == 1 and out["median_lead_days"] == 10
    assert out["recall_chance"] < 0.8 and out["p_recall"] < 0.1


def test_event_episodes_gap_is_floored_to_whole_days():
    starts = [T("2021-01-01"), T("2021-01-15 23:00"), T("2021-01-31")]  # gaps 14d 23h, then 15d 1h
    events = pd.DataFrame({"turbine": 1, "code": 1510, "status": "Warning", "message": "gear",
                           "start": starts, "end": pd.NaT})
    out = ev.event_episodes(events, ev.STRONG)
    assert out["start"].tolist() == [T("2021-01-01"), T("2021-01-31")]
    assert out["end"].tolist() == [T("2021-01-15 23:00"), T("2021-01-31")]
    assert out["events"].tolist() == [2, 1]


def test_match_window_ends_are_inclusive():
    ep = pd.DataFrame({"turbine": [1], "start": [T("2021-03-01")], "end": [T("2021-03-05")]})
    # alerts start 60 days before the episode, 59 days before, and on its last day
    al = pd.DataFrame({"turbine": [1, 1, 1],
                       "start": [T("2020-12-31"), T("2021-01-01"), T("2021-03-05")],
                       "end": [T("2021-01-01"), T("2021-01-30"), T("2021-03-06")]})
    caught, lead, useful = ev.match(al, ep)
    assert caught.tolist() == [True] and lead[0] == 60
    # the first alert's window ends 2021-01-31, the second's on 2021-03-01, the episode start
    assert useful.tolist() == [False, True, False]
    # an alert that only starts during the episode still catches it, with a negative lead
    caught, lead, _ = ev.match(al.iloc[[2]], ep)
    assert caught.tolist() == [True] and lead[0] == -4
    caught, _, _ = ev.match(al.iloc[[0]], ep, lookback=59)
    assert caught.tolist() == [False]


class FixedOffsets:
    """Stands in for a numpy Generator: integers() hands out the given offsets in turn."""

    def __init__(self, *offsets):
        self.offsets = iter(offsets)

    def integers(self, high):
        return next(self.offsets)


def test_shifted_uses_one_offset_per_turbine_and_wraps_starts():
    al = pd.DataFrame({
        "turbine": [1, 1, 2],
        "start": pd.to_datetime(["2020-02-01", "2024-12-20", "2021-01-01"]),
        "end": pd.to_datetime(["2020-02-05", "2024-12-30", "2021-01-03"]),
    })
    out = ev.shifted(al, FixedOffsets(20, 100))
    # turbine 1 moves 20 days: 2024-12-20 passes 2025-01-01 and wraps to 2020-01-09; its end does not wrap
    assert out["start"].tolist() == [T("2020-02-21"), T("2020-01-09"), T("2021-04-11")]
    assert out["end"].tolist() == [T("2020-02-25"), T("2020-01-19"), T("2021-04-13")]
    # an offset of zero leaves the alerts where they were
    assert ev.shifted(al, FixedOffsets(0, 0)).equals(al)


@pytest.mark.filterwarnings("ignore:All-NaN slice")  # nothing caught, so no lead time
def test_evaluate_ties_count_towards_the_p_value():
    # the alerts and the episode are on different turbines, so every shuffle scores exactly what the
    # real alerts score (zero), and every shuffle counts as doing at least as well
    al = pd.DataFrame({"turbine": [1], "start": [T("2021-03-01")], "end": [T("2021-03-03")]})
    ep = pd.DataFrame({"turbine": [2], "start": [T("2021-03-10")], "end": [T("2021-03-11")]})
    out = ev.evaluate(al, ep, n_shuffles=20)
    assert out["recall"] == 0 and out["recall_chance"] == 0 and out["p_recall"] == 1
    assert out["precision"] == 0 and out["precision_chance"] == 0 and out["p_precision"] == 1


def test_evaluate_shuffles_within_the_given_window():
    # a one-day window leaves a single possible offset, so the shuffles reproduce the real alerts
    al = pd.DataFrame({"turbine": [1], "start": [T("2021-03-01")], "end": [T("2021-03-01")]})
    ep = pd.DataFrame({"turbine": [1], "start": [T("2021-03-10")], "end": [T("2021-03-11")]})
    out = ev.evaluate(al, ep, n_shuffles=10, start=T("2021-03-01"), end=T("2021-03-02"))
    assert out["recall"] == 1 and out["recall_chance"] == 1 and out["p_recall"] == 1
    assert out["precision_chance"] == 1
