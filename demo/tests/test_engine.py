"""Tests for the GE16 prediction engine. Run from ge16-predictor/:  python -m pytest demo/tests -q"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from demo.src import backtest as B, blocs, config as C, features as F, loader, models as M, scenario as S, \
    turnout as T, uncertainty as U, validation as V

EXPECTED_CANDIDATES = {12: 479, 13: 579, 14: 687, 15: 945}


# ----------------------------------------------------------------------------- data loading
@pytest.mark.parametrize("ge", C.ELECTIONS)
def test_record_counts(ge):
    assert len(loader.load_seats(ge)) == 222
    assert loader.load_seats(ge)["code"].nunique() == 222
    assert len(loader.load_candidates(ge)) == EXPECTED_CANDIDATES[ge]


def test_ge12_zero_vote_seats_preserved():
    s = loader.load_seats(12)
    assert (~s["has_vote_data"]).sum() == 8
    c = loader.load_candidates(12)
    assert c["zero_vote_record"].sum() == 8  # zero-vote records kept, not dropped


def test_postal_streams_have_no_denominator_and_are_excluded_from_turnout():
    st = loader.load_saluran_stats(15)
    post = st[st["is_postal"]]
    assert len(post) == 222 and (post["voters_total"] == 0).all()
    t = loader.seat_turnout()
    t15 = t[t["ge"] == 15]
    inperson = st[~st["is_postal"]].groupby("code")[["ballots_issued", "voters_total"]].sum()
    expected = inperson["ballots_issued"] / inperson["voters_total"] * 100
    got = t15.set_index("code")["turnout_inperson"]
    assert np.allclose(got.sort_index(), expected.sort_index())
    assert got.between(0, 100).all()


def test_walkover_turnout_is_undefined():
    t = loader.seat_turnout()
    t12 = t[t["ge"] == 12]
    assert (~t12["turnout_valid"]).sum() == 8
    assert t12.loc[~t12["turnout_valid"], "turnout_inperson"].isna().all()


def test_validation_checks_pass():
    checks = V.run_checks()
    failed = checks[checks["status"] == "FAIL"]
    assert failed.empty, failed.to_string()


# ----------------------------------------------------------------------------- blocs & features
def test_bloc_assignment_keeps_party_and_coalition_distinct():
    c = blocs.candidates_with_bloc(15)
    grs = c[c["coalition"] == "GRS"]
    assert (grs["bloc"] == "GRS").all()  # BEBAS under GRS stays GRS, not IND
    assert (c.loc[(c["coalition"] == "ALONE") & (c["party"] == "BEBAS"), "bloc"] == "IND").all()
    assert (c.loc[c["coalition"] == "ALONE"].query("party != 'BEBAS'")["bloc"] ==
            c.loc[c["coalition"] == "ALONE"].query("party != 'BEBAS'")["party"]).all()


def test_seat_shares_sum_to_100():
    r = blocs.seat_bloc_results(14)
    assert np.allclose(r.groupby("code")["share"].sum(), 100)


def test_lineage_pn_ge14_uses_member_parties():
    lin = blocs.lineage_shares(15, 14)
    pn = lin[lin["bloc"] == "PN"]
    members = set(blocs.party_to_bloc(15).query("bloc == 'PN'")["lineage_key"])
    c14 = loader.load_candidates(14)
    expected = c14[c14["party_uid"].isin(members)]["total_votes"].sum()
    assert pn["lin_votes"].sum() == expected


def test_no_future_leakage_in_features(monkeypatch):
    """Scrambling the target election's votes must not change any feature."""
    before = F.build_transition(15)[F.FEATURES + ["code", "bloc"]].sort_values(["code", "bloc"]).reset_index(drop=True)
    orig = loader.load_candidates

    def scrambled(ge):
        df = orig(ge)
        if ge == 15:
            df = df.copy()
            df["total_votes"] = np.random.default_rng(0).permutation(df["total_votes"].to_numpy())
        return df

    monkeypatch.setattr(loader, "load_candidates", scrambled)
    after = F.build_transition(15)[F.FEATURES + ["code", "bloc"]].sort_values(["code", "bloc"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


def test_training_uses_only_earlier_elections():
    for t in [13, 14, 15, F.FUTURE_GE]:
        tr = B.training_rows(t)
        assert (tr["target_ge"] < t).all()
    assert set(B.training_rows(13)["target_ge"]) == {12}  # GE11 -> GE12 only


def test_comparability_classes():
    assert F.comparability("P.140", "Peninsular", 12, 13) == "same_delimitation"
    assert F.comparability("P.106", "Peninsular", 13, 14) == "redelineated_low_area_overlap"
    assert F.comparability("P.192", "Sarawak", 13, 14) == "redelineated_high_area_overlap"
    assert F.comparability("P.195", "Sarawak", 13, 14) == "redelineated_low_area_overlap"
    assert F.comparability("P.219", "Sarawak", 11, 12) == "redelineated_unaudited"
    assert F.comparability("P.170", "Sabah", 14, 15) == "redelineated_high_area_overlap"
    assert F.comparability("P.170", "Sabah", 13, 14) == "same_delimitation"


# ----------------------------------------------------------------------------- models & backtest
def test_normalise_and_winners():
    df = pd.DataFrame({"code": ["A", "A", "B", "B", "B"], "bloc": ["X", "Y", "X", "Y", "Z"],
                       "raw_pred": [30, 10, -5, 20, 20.5]})
    df["p"] = M.normalise(df)
    assert np.allclose(df.groupby("code")["p"].sum(), 100)
    assert (df["p"] > 0).all()
    w = M.winners(df, "p")
    assert w.loc["A", "winner"] == "X" and w.loc["B", "winner"] == "Z"
    assert w.loc["A", "margin"] == pytest.approx(50.0)


def test_persistence_reproduces_previous_share_when_contest_unchanged():
    d = F.transition(F.FUTURE_GE)
    p = M.make("persistence").predict(d)
    ge15 = blocs.seat_bloc_results(15).set_index(["code", "bloc"])["share"]
    got = pd.Series(p.to_numpy(), index=pd.MultiIndex.from_frame(d[["code", "bloc"]]))
    ge15 = ge15.reindex(got.index)  # seats where a dissolved party stood are renormalised
    ge15 = ge15 / ge15.groupby(level="code").transform("sum") * 100
    assert np.allclose(got.sort_index(), ge15.reindex(got.index).sort_index(), atol=0.2)


def test_backtest_respects_data_availability():
    assert not B.evaluable(M.make("ridge"), 12)[0]
    assert not B.evaluable(M.make("national_swing"), 12)[0]
    assert B.evaluable(M.make("ridge"), 13)[0]  # GE11 supplies the training transition
    assert B.evaluable(M.make("ridge"), 14)[0]
    p = B.predict_target("ridge", 15)
    sc = B.score(p)
    assert 0 <= sc["winner_accuracy"] <= 1 and sc["seats"] == 222
    assert np.allclose(p.groupby("code")["pred_share"].sum(), 100)


# ----------------------------------------------------------------------------- uncertainty
def test_simulation_probabilities():
    df = pd.DataFrame({"code": ["A", "A", "B", "B"], "bloc": ["X", "Y", "X", "Y"], "s": [60, 40, 45, 55]})
    prob, draws = U.simulate(df, "s", {"sigma_bloc": 0.0, "sigma_seat": 0.0}, n_sims=50)
    assert list(prob) == [1, 0, 0, 1]
    assert (draws.sum(axis=1) == 2).all()
    prob, _ = U.simulate(df, "s", {"sigma_bloc": 3.0, "sigma_seat": 5.0}, n_sims=2000)
    assert np.allclose(pd.Series(prob).groupby(df["code"]).sum(), 1)
    assert 0.5 < prob[0] < 1


def test_every_simulated_seat_has_exactly_one_winner_even_after_a_huge_shock():
    df = pd.DataFrame({"code": ["A", "A", "B"], "bloc": ["X", "Y", "X"], "s": [2.0, 1.0, 5.0]})
    _, draws = U.simulate(df, "s", {"sigma_bloc": 50.0, "sigma_seat": 5.0, "shift_df": 1}, n_sims=2000)
    assert (draws.sum(axis=1) == 2).all()


# ----------------------------------------------------------------------------- scenario
def _base():
    d = pd.DataFrame({"code": ["A", "A", "B", "B"], "seat": ["A", "A", "B", "B"], "state": ["S1", "S1", "S2", "S2"],
                      "bloc": ["X", "Y", "X", "Y"], "share": [52.0, 48.0, 40.0, 60.0]})
    d["base_turnout"] = 70.0
    d["base_valid_votes"] = 10000.0
    return d


def test_zero_scenario_is_identity():
    d = S.apply_scenario(_base(), "share")
    assert np.allclose(d["scn_share"], d["share"])


def test_swing_flips_seat_and_totals_conserve_seats():
    d = S.apply_scenario(_base(), "share", national_swing={"Y": 5})
    seats, totals = S.scenario_seats(d, "share")
    assert seats.set_index("code").loc["A", "scn_winner"] == "Y"
    assert totals["scenario_seats"].sum() == 2 == totals["baseline_seats"].sum()
    assert np.allclose(d.groupby("code")["scn_share"].sum(), 100)


def test_state_swing_only_in_state():
    d = S.apply_scenario(_base(), "share", state_swing={("S2", "X"): 10})
    a = d[d["code"] == "A"]
    assert np.allclose(a["scn_share"], a["share"])


def test_uniform_turnout_change_keeps_shares_but_mix_moves_them():
    d = S.apply_scenario(_base(), "share", turnout_delta_pp=5)
    assert np.allclose(d["scn_share"], d["share"])
    assert np.allclose(d["scn_turnout"], 75)
    d2 = S.apply_scenario(_base(), "share", turnout_delta_pp=10, turnout_mix={"Y": 1.0})
    a = d2[(d2["code"] == "A") & (d2["bloc"] == "Y")]
    assert a["scn_share"].iloc[0] > 48


# ----------------------------------------------------------------------------- turnout
def test_turnout_backtest_and_forecast():
    m, _ = T.backtest()
    ev = m[m["status"] == "evaluated"]
    assert set(ev["target"]) == {"GE13", "GE14", "GE15"}
    assert (ev["mae_pp"] < 15).all()
    f = T.forecast_ge16()
    assert len(f) == 222 and f["pred_turnout"].between(0, 100).all()


# ----------------------------------------------------------------------------- phase 1 regressions
def test_cached_frames_cannot_be_corrupted_by_a_caller():
    c = loader.load_candidates(15)
    c["bloc"] = "X"
    c["total_votes"] = 0
    fresh = loader.load_candidates(15)
    assert "bloc" not in fresh and fresh["total_votes"].sum() > 0
    t = F.transition(16)
    t["pred_share"] = 1
    assert "pred_share" not in F.transition(16)


def test_new_party_gets_no_swing():
    """KDM first stood at GE15: its whole vote must not be counted as a swing and added again."""
    d = F.transition(F.FUTURE_GE)
    kdm = d[d["bloc"] == "KDM"]
    assert len(kdm) and (kdm["l4l_state_swing"] == 0).all() and (kdm["l4l_state_seats"] == 0).all()


def test_swing_uses_only_seats_contested_both_times():
    d = F.transition(F.FUTURE_GE)
    got = d[(d["bloc"] == "PH") & (d["state"] == "Selangor")].iloc[0]
    a, b = (blocs.lineage_shares(15, g).query("bloc == 'PH' and state == 'Selangor' and lin_contested")
            for g in (15, 14))
    common = set(a["code"]) & set(b["code"])
    a, b = (x[x["code"].isin(common)] for x in (a, b))
    exp = (a["lin_votes"].sum() / a["lin_valid"].sum() - b["lin_votes"].sum() / b["lin_valid"].sum()) * 100
    assert got["l4l_state_swing"] == pytest.approx(exp)
    assert got["l4l_state_seats"] == len(common)


def test_dissolved_party_not_forecast():
    d = F.transition(F.FUTURE_GE)
    assert "PSB" not in set(d["bloc"]) and d["code"].nunique() == 222


def test_forecast_responds_to_the_results():
    """Nothing is hardcoded: changing GE15 shares changes the forecast."""
    d = F.transition(F.FUTURE_GE)
    m = M.make("state_swing")
    before = M.winners(d.assign(p=m.predict(d)), "p")["winner"].value_counts()
    d2 = d.assign(lin_share=d["lin_share"].where(d["bloc"] != "PN", 0.0))
    after = M.winners(d2.assign(p=m.predict(d2)), "p")["winner"].value_counts()
    assert after.get("PN", 0) < before["PN"]


def test_scenario_swing_is_exact_and_opponents_absorb_it_proportionally():
    d = pd.DataFrame({"code": ["A"] * 3, "seat": "A", "state": "S", "bloc": ["X", "Y", "Z"], "share": [40.0, 40.0, 20.0],
                      "base_turnout": 70.0, "base_valid_votes": 1000.0})
    out = S.apply_scenario(d, "share", national_swing={"X": 6}).set_index("bloc")["scn_share"]
    assert out["X"] == pytest.approx(46) and out["Y"] == pytest.approx(36) and out["Z"] == pytest.approx(18)
    both = S.apply_scenario(d, "share", national_swing={"X": 6, "Y": -6}).set_index("bloc")["scn_share"]
    assert both.to_dict() == pytest.approx({"X": 46, "Y": 34, "Z": 20})


def test_scenario_limits():
    d = S.apply_scenario(_base(), "share", national_swing={"X": 15, "Y": 15}, turnout_delta_pp=40)
    assert np.allclose(d.groupby("code")["scn_share"].sum(), 100) and (d["scn_turnout"] <= 100).all()
    d = S.apply_scenario(_base(), "share", national_swing={"X": -100, "Y": -100})
    assert np.allclose(d["scn_share"], d["share"])
    d = S.apply_scenario(_base(), "share", turnout_delta_pp=-70)
    assert np.isfinite(d["scn_share"]).all()


def test_scenario_turnout_leaves_postal_votes_alone():
    b = _base().assign(base_inperson_votes=7000.0)
    d = S.apply_scenario(b, "share", turnout_delta_pp=7)  # +10% of in-person votes
    assert d.groupby("code")["scn_votes"].sum().tolist() == pytest.approx([10700, 10700])


def test_fold_minor_keeps_the_largest_not_the_most_frequent():
    from demo.src import ui
    s = pd.Series(["tiny", "tiny", "tiny", "big"])
    assert list(ui.fold_minor(s, pd.Series([1, 1, 1, 100]), keep=1)) == ["Others"] * 3 + ["big"]


def test_calculation_audit_passes():
    from demo.src import pipeline
    res = pipeline.run(write=False, n_sims=500, verbose=False)
    assert (res["audit"]["status"] == "PASS").all(), res["audit"].to_string()
    assert res["run_meta"]["data_fingerprint"]


# ----------------------------------------------------------------------------- phase 2: national & state
from demo.src import landscape as L, state_elections as SE  # noqa: E402


@pytest.fixture(scope="module")
def res():
    from demo.src import pipeline
    return pipeline.run(write=False, n_sims=500, verbose=False)


def test_state_draws_add_up_to_national_draws(res):
    sd, nd = res["state_draws"], res["seat_draws"]
    for b in nd.columns:
        total = sd[[c for c in sd.columns if c.split("|")[1] == b]].sum(axis=1)
        assert (total == nd[b]).all()
    assert (sd.sum(axis=1) == 222).all()


def test_government_split_adds_up(res):
    gd, nd = res["government_draws"], res["seat_draws"]
    assert (gd[["PN: PAS and others", "PN: BERSATU"]].sum(axis=1) == nd["PN"]).all()
    pt = L.government_point(res["forecast_rows"])
    assert sum(pt.values()) == 222
    c = L.coalition_chance(nd, list(nd.columns))
    assert c["prob_majority"] == 1.0 and c["p10"] == 222


def test_minimal_majorities_are_minimal(res):
    pt = res["forecast_projection"].set_index("bloc")["projected_seats"].to_dict()
    mm = L.minimal_majorities(res["seat_draws"], ["PH", "PN", "BN", "GPS", "GRS"], pt)
    for combo in mm["combination"]:
        n = [pt[b] for b in combo.split(" + ")]
        assert sum(n) >= 112 and all(sum(n) - x < 112 for x in n)


def test_every_state_is_listed(res):
    assert len(res["state_summary"]) == 16 and res["state_summary"]["seats"].sum() == 222


def test_party_trend_matches_results():
    p = L.party_trend()
    c = loader.load_candidates(15)
    assert p[p["ge"] == 15]["seats"].sum() == 222 - ((c["candidate_rank"] == 1) & (c["party"] == "BEBAS")).sum()
    assert p[(p["ge"] == 15) & (p["party"] == "PAS")]["seats"].iloc[0] == 43


headline = pytest.mark.skipif(loader.load_headline_ballots().empty, reason="headline data not collected")


@headline
def test_headline_file_agrees_with_processed_results():
    b = loader.load_headline_ballots()
    for g in C.ELECTIONS:
        x = b[(b["election"] == f"GE-{g}")]
        assert x["votes"].sum() == loader.load_candidates(g)["total_votes"].sum()
    assert not {"sex", "ethnicity", "age"} & set(b.columns)


@headline
def test_full_roll_turnout():
    t = L.turnout_trend().query("state == 'Malaysia'").set_index("ge")["turnout"]
    assert t[15] == pytest.approx(74.70, abs=0.01) and t[14] == pytest.approx(82.33, abs=0.01)


@headline
def test_state_elections_exclude_pending():
    e, r = SE.elections(), SE.results()
    pend = e[e["status"] == "pending"]
    for p in pend.itertuples():
        assert r[(r["state"] == p.state) & (r["election"] == p.election)].empty
    seats = r.groupby(["state", "election"])["seats"].sum()
    exp = e[e["status"] == "completed"].set_index(["state", "election"])["seats"]
    assert (seats == exp.reindex(seats.index)).all()


# ----------------------------------------------------------------------------- phase 3: DUN & polling districts
from demo.src import local as X  # noqa: E402


@pytest.mark.parametrize("ge", C.ELECTIONS)
def test_channel_votes_reconcile_with_seat_results(ge):
    v = X.channel_votes(ge)
    assert not {"sex", "ethnicity", "age"} & set(v.columns)
    got = v.groupby("code")["votes"].sum()
    exp = loader.load_seats(ge).set_index("code")["total_valid_votes"]
    exp = exp[exp > 0]
    assert (got.reindex(exp.index) == exp).all()


def test_dun_areas_are_complete_and_unique():
    a = X.dun_areas()
    assert len(a) == 600 and not a.duplicated(["state", "dun_code"]).any()


def test_dun_parliament_votes_exclude_postal_only():
    v = X.channel_votes(15)
    exp = v[(v["stream"] != "postal") & v["dun_code"].notna()]["votes"].sum()
    p = X.parliament_vote_by_dun(15)
    assert p["votes"].sum() == exp
    assert np.allclose(p.groupby(["state", "dun_code"])["share"].sum(), 100)


@headline
def test_dun_results():
    r = X.latest_dun_results()
    assert len(r) == 600 and (r["date"] <= pd.Timestamp("2027-01-01")).all()
    j = r[(r["state"] == "Johor") & (r["dun_code"] == "N.02")].iloc[0]
    assert j["winner_bloc"] == "BN" and j["votes"] == 12522  # matches the SPR winner table
    pend = loader.load_headline_ballots().query("result == 'pending'")
    c = X.dun_candidates()
    assert not c.merge(pend, on=["state", "seat", "date", "candidate_uid"]).shape[0]


@headline
@pytest.mark.skipif(not C.SPR_RESULTS_FILE.with_name("keputusan-pru-(dun).csv").exists(), reason="SPR file is a manual download")
def test_dun_winner_votes_match_spr():
    import pandas as _pd
    spr = _pd.read_csv(C.DATA_DIR / "manual_inbox/spr_results_official/keputusan-pru-(dun).csv")
    spr = spr[(spr["NEGERI"] == "JOHOR") & (spr["TAHUN"] == 2026)]
    spr["dun_code"] = spr["KAWASAN (DUN)"].str.extract(r"^(N\.\d+)")[0]
    r = X.dun_results()
    r = r[(r["state"] == "Johor") & (r["date"].dt.year == 2026)].set_index("dun_code")["votes"]
    m = spr.set_index("dun_code")["UNDI"].astype(str).str.replace(",", "").astype(int)
    assert (r.reindex(m.index) == m).mean() > 0.95


@headline
def test_dun_swing_never_crosses_a_boundary_change():
    for s, d in [("Johor", "N.01"), ("Sabah", "N.10"), ("Sarawak", "N.20")]:
        for t in X.dun_swing(s, d)["transition"]:
            y0, y1 = t.split("→")
            assert X.dun_vintage(s, f"{y0}-06-01") == X.dun_vintage(s, f"{y1}-06-01")


def test_polling_district_comparison_rules():
    assert X.dm_comparable("Johor", 14, 15)[0] and X.dm_comparable("Johor", 12, 13)[0]
    assert not X.dm_comparable("Johor", 13, 14)[0] and not X.dm_comparable("Sabah", 14, 15)[0]
    assert X.dm_change("P.170", "Sabah", 14, 15).empty
    ch = X.dm_change("P.140", "Johor", 14, 15)
    assert len(ch) and np.allclose(ch["change_pp"], ch["share_after"] - ch["share_before"])


def test_small_channels_are_not_broken_down():
    for code in ["P.140", "P.001", "P.222"]:
        c = X.channels(15, code)
        sh = [x for x in c.columns if x.startswith("share_")]
        assert c.loc[c["votes_valid"] < X.MIN_VOTES, sh].isna().all().all()
        assert c.loc[c["stream"] == "postal", "turnout"].isna().all()


def test_polling_district_boundaries_match_results():
    s = X.channel_stats(15)
    s = s[s["stream"] == "ordinary"]
    for reg in ["Peninsular", "Sabah", "Sarawak"]:
        b = loader.load_area_boundaries("dm", reg, C.DELIMITATION[reg][15])
        if b is not None:
            assert not set(s[s["region"] == reg]["dm_code"]) - set(b["code_dm"])
