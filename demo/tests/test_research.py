"""Tests for the research pipeline. Tests marked `needs_run` read the outputs of `python -m demo.src.research.run`."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from demo.src import backtest as B, config as C, features as F, loader, models as M, scenario as S
from demo.src.research import catalogue, experiments as E, intervals as I, socio_data as D, socio_stats as SS, turnout_ml as T, \
    validation_report as VR, winner as W

# The saved models are not in git, so a fresh copy has the stored results without them.
needs_run = pytest.mark.skipif(not (E.OUT / "run.json").exists() or not any(E.TRAINED.glob("*.joblib")),
                               reason="research pipeline has not been run")


# ------------------------------------------------------------------ GE11 and boundaries
def test_ge11_is_training_history_only():
    s = loader.load_seats(11)
    assert len(s) == 191 and "Sarawak" not in set(s["region"])
    assert set(s["seat"]) == set(loader.load_seats(12).query("region != 'Sarawak'")["seat"])
    assert 11 not in C.ELECTIONS and 11 not in B.TARGETS and 12 not in B.TARGETS
    assert not (F.transition(12)["region"] == "Sarawak").any()


@pytest.mark.parametrize("target", [13, 14, 15, 16])
def test_no_training_row_is_from_the_target_or_later(target):
    assert B.training_rows(target)["target_ge"].max() < target
    assert T.train_rows(target)["target_ge"].max() < target


def test_every_seat_has_an_audited_boundary_class():
    t = F.comparability_table()
    assert not t["comparability"].isin(["redelineated_unaudited", "redelineated_no_overlap_record"]).any()


def test_processed_tables_follow_from_the_raw_files(tmp_path, monkeypatch):
    from demo.src import rebuild
    monkeypatch.setattr(rebuild, "OUT", tmp_path)
    t = rebuild.run()
    assert len(t) == 8 and t["identical"].all(), t.to_string()


def test_missing_tables_are_made_and_existing_ones_are_never_replaced(tmp_path, monkeypatch):
    from demo.src import build
    stored = {p.name: p.read_bytes().replace(b"\r\n", b"\n") for p in build.targets()}
    for name in ("HIST_DIR", "BOUNDARY_AUDIT_DIR", "XVAL_DIR"):
        monkeypatch.setattr(C, name, tmp_path / name)
    made = build.run()
    assert len(made) == 10 and not list(tmp_path.rglob("*.part"))
    for p in made:
        assert p.read_bytes().replace(b"\r\n", b"\n") == stored[p.name], p.name
    made[0].write_text("kept")
    made[1].unlink()
    assert build.run() == [made[1]] and made[0].read_text() == "kept"


def test_a_simple_rule_is_kept_unless_clearly_beaten():
    m = pd.DataFrame([{"model": k, "target": t, "e": e} for k, es in {"simple": [10, 10, 10], "slightly": [9.8, 9.8, 9.8],
                      "once": [5, 11, 11], "clearly": [9, 9, 10.5]}.items() for t, e in zip("ABC", es)])
    assert I.simplest_good_enough(m, "e", ["simple"]) == "clearly"
    assert I.simplest_good_enough(m[m["model"] != "clearly"], "e", ["simple"]) == "simple"


def test_national_share_is_not_a_model_input():
    assert "lin_national_share" not in F.FEATURES


# ------------------------------------------------------------------ socioeconomic
def test_every_seat_value_matches_a_seat_and_is_plausible():
    d = D.long_table()
    assert set(d["code"]) == set(loader.load_seats(15)["code"]) and not d.duplicated(["code", "variable", "year"]).any()
    w = d.groupby("variable")["value"].agg(["min", "max"])
    for v in ["poverty", "unemployment", "participation", "noncitizen"]:
        assert 0 <= w.loc[v, "min"] and w.loc[v, "max"] <= 100
    assert 0 < w.loc["gini", "min"] and w.loc["gini", "max"] < 1


def test_seat_values_equal_the_source_file():
    raw = pd.read_parquet(loader._latest_raw("dosm_hh_income_parlimen", "*.parquet"))
    raw["code"], raw["year"] = raw["parlimen"].str[:5], pd.to_datetime(raw["date"]).dt.year
    ours = D.long_table().query("variable == 'income_median'").set_index(["code", "year"])["value"]
    assert (ours - raw.set_index(["code", "year"])["income_median"]).abs().max() == 0


def test_prediction_never_uses_conditions_from_election_year_or_later():
    _, used = D.panel(2022, strict=True)
    assert used and max(used.values()) < 2022
    t = D.temporal_table()
    assert (t[t["election"].isin(["GE12", "GE13", "GE14"])]["status"] == "no pre-election data").all()


def test_state_and_district_figures_are_not_given_to_seats():
    other = D.CATALOGUE[D.CATALOGUE["level"] != "parliament"]["variable"]
    assert not set(other) & set(D.long_table()["variable"])


def test_every_variable_is_documented():
    assert D.dictionary()[["definition", "unit", "source_id", "source_url", "limitations", "geographic_method"]].notna().all().all()


def test_moran_finds_a_pattern_and_finds_none_in_noise():
    codes = loader.load_seats(15).set_index("code").index
    rng = np.random.default_rng(1)
    assert SS.moran(SS.analysis_table().set_index("code")["log_density"], 199)["p_value"] < .05
    assert abs(SS.moran(pd.Series(rng.normal(size=len(codes)), index=codes), 199)["moran_i"]) < .15


# ------------------------------------------------------------------ validation catches bad data
def _corrupt(monkeypatch, change):
    b, s = VR._raw(15)
    b, s = change(b.copy(), s.copy())
    monkeypatch.setattr(VR, "_raw", lambda ge: (b, s))
    return set(VR.check_election(15).query("result == 'ERROR'")["check"])


def test_clean_data_has_no_errors():
    assert not (VR.check_election(15)["result"] == "ERROR").any()


def test_validation_catches_negative_votes(monkeypatch):
    def f(b, s):
        b.loc[0, "votes"] = -5
        return b, s
    assert "Negative votes" in _corrupt(monkeypatch, f)


def test_validation_catches_duplicates(monkeypatch):
    assert "Duplicate candidate records in one channel" in _corrupt(monkeypatch, lambda b, s: (pd.concat([b, b.head(1)]), s))


def test_validation_catches_missing_identifiers(monkeypatch):
    def f(b, s):
        b.loc[0, "party_uid"], b.loc[1, "candidate_uid"] = None, None
        return b, s
    got = _corrupt(monkeypatch, f)
    assert {"Missing candidate identifier", "Missing party or coalition identifier"} <= got


def test_validation_catches_a_missing_channel_and_a_zero_denominator(monkeypatch):
    def f(b, s):
        i = s.index[(s["voters_total"] > 0) & (s["ballots_issued"] > 0)][0]
        s.loc[i, "voters_total"] = 0
        return b, s.drop(index=s.index[-1])
    got = _corrupt(monkeypatch, f)
    assert "Channels in only one of the two files" in got and "Ordinary channels with no voter count" in got


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("name", list(M.MODEL_FACTORIES))
def test_every_share_model_gives_valid_shares_on_a_held_out_election(name):
    p = B.predict_target(name, 14)
    assert np.isfinite(p["pred_share"]).all() and p["pred_share"].between(0, 100).all()
    assert np.allclose(p.groupby("code")["pred_share"].sum(), 100)


@pytest.mark.parametrize("key", W.ORDER)
def test_winner_chances_add_to_one(key):
    t = F.transition(14)
    t = t[t["has_vote_data"]]
    p = W.make(key).fit(B.training_rows(14)).predict(t)
    assert (p >= 0).all() and np.allclose(pd.Series(p, t.index).groupby(t["code"]).sum(), 1)


def test_winner_scores_on_a_perfect_and_a_hopeless_forecast():
    t = pd.DataFrame({"code": ["a", "a", "b", "b"], "bloc": list("XYXY"), "actual_won": [1, 0, 0, 1], "prob": [1., 0, 0, 1]})
    good, bad = W.score(t), W.score(t.assign(prob=1 - t["prob"]))
    assert good["accuracy"] == 1 and good["brier"] == 0 and bad["accuracy"] == 0 and bad["brier"] == 2


@pytest.mark.parametrize("key", T.ORDER)
def test_turnout_models_stay_in_range(key):
    p = T.TurnoutModel(key).fit(T.train_rows(16)).predict(T.transition(16))
    assert len(p) == 222 and (p >= 0).all() and (p <= 100).all()


def test_turnout_excludes_seats_without_a_poll():
    assert T.transition(13)["src_valid"].sum() == 222 - 8
    assert T.train_rows(16)["actual"].between(1, 100).all()


def test_training_is_reproducible():
    a, b = (B.predict_target("gbm", 14)["pred_share"].to_numpy() for _ in range(2))
    assert np.array_equal(a, b)


# ------------------------------------------------------------------ intervals
def test_intervals_are_ordered_and_cover_what_they_were_built_from():
    rng = np.random.default_rng(0)
    x = rng.uniform(20, 80, 500)
    y = x + rng.normal(0, 5, 500)
    iv = I.apply(x, I.half_widths(x, y))
    assert (iv["lo90"] <= iv["lo80"]).all() and (iv["hi80"] <= iv["hi90"]).all()
    assert .78 <= ((y >= iv["lo80"]) & (y <= iv["hi80"])).mean() <= .85


def test_interval_coverage_is_only_measured_on_later_elections():
    p = pd.DataFrame({"model": "m", "target_ge": [13] * 50 + [14] * 50, "p": 50.0, "a": np.r_[np.full(50, 51.0), np.full(50, 80.0)]})
    c = I.coverage(p, "m", "p", "a")
    assert set(c["target"]) == {"GE14"} and (c["achieved"] == 0).all()


# ------------------------------------------------------------------ scenarios
def test_seat_swing_changes_only_that_seat():
    d = F.transition(16)[["code", "seat", "state", "bloc", "lin_share"]].assign(base_turnout=75.0, base_valid_votes=1000.0)
    d["share"] = M.normalise(d.rename(columns={"lin_share": "raw_pred"}))
    c, b = d.iloc[0][["code", "bloc"]]
    x = S.apply_scenario(d, "share", seat_swing={(c, b): 5.0})
    moved = x[(x["scn_share"] - x["share"]).abs() > 1e-9]
    assert set(moved["code"]) == {c} and np.allclose(x.groupby("code")["scn_share"].sum(), 100)


def test_sensitivity_rises_with_support():
    d = F.transition(16)[["code", "seat", "state", "bloc", "lin_share"]].copy()
    d["share"] = M.normalise(d.rename(columns={"lin_share": "raw_pred"}))
    s = S.sensitivity(d, "share", ["PH"], swings=[-10, 0, 10])["seats"].tolist()
    assert s == sorted(s) and s[0] < s[-1]


# ------------------------------------------------------------------ further studies
def test_signals_only_come_from_between_the_two_elections():
    from demo.src.research import signals as G
    for t in (13, 14, 15):
        lo, hi = G._window(t)
        assert pd.Timestamp(C.ELECTION_DATES[t - 1]) < lo and hi < pd.Timestamp(C.ELECTION_DATES[t])
        assert "Sarawak" in set(loader.load_seats(15).set_index("code").loc[G.state_signal(t)["code"].unique(), "state"])


def test_every_dun_has_a_parent_seat_and_unfinished_elections_are_left_out():
    from demo.src.research import signals as G
    s = G.state_signal(16)  # raises if a DUN has no parent
    assert not s["source"].str.contains("Dec 2026").any()


def test_weight_zero_is_the_published_forecast_and_shares_stay_valid():
    from demo.src.research import signals as G
    sig = G.state_signal(15)
    a, b = G.blended(15, sig, 0), G.blended(15, sig, .5)
    assert np.allclose(a["pred_share"], M.make("persistence").predict(a))
    assert np.allclose(b.groupby("code")["pred_share"].sum(), 100)


def test_a_seat_where_a_main_bloc_stood_aside_is_not_comparable():
    from demo.src.research import signals as G
    t = F.transition(16)
    t = t[t["code"] == "P.140"]
    sig = t[["code", "bloc"]].assign(signal=30.0, stood_everywhere=True)
    assert G.comparable_seats(16, sig) == {"P.140"}
    assert G.comparable_seats(16, sig.assign(stood_everywhere=sig["bloc"] != "BN")) == set()


def test_spatial_models_recover_known_answers():
    from demo.src.research import spatial as SP
    w, keep = SP.weights(loader.load_seats(15)["code"].tolist())
    n, rng = len(w), np.random.default_rng(3)
    assert np.allclose(w.sum(axis=1), 1)
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    inv, e = np.linalg.inv(np.eye(n) - .6 * w), rng.normal(size=n)
    err, lag = SP.fit(x @ [1, 2] + inv @ e, x, w, "error"), SP.fit(inv @ (x @ [1, 2] + e), x, w, "lag")
    for f in (err, lag):
        assert abs(f["spatial"] - .6) < .2 and abs(f["b"][1] - 2) < .25 and f["lr_p"] < .01 and (f["se"] > 0).all()
    assert abs(SP.fit(x @ [1, 2] + e, x, w, "error")["spatial"]) < .3


def test_heavy_tails_widen_the_ranges():
    from demo.src import uncertainty as U
    sc = {"sigma_bloc": 8.0, "sigma_seat": 5.0}
    assert U.half_width([40], {**sc, "shift_df": 3})[0] > U.half_width([40], sc)[0]
    assert abs(U.half_width([40], sc)[0] - 1.2816 * np.hypot(8, 5)) < .3


def test_error_model_uses_heavy_tails_matched_to_the_number_of_elections():
    from demo.src import uncertainty as U
    p = B.run_backtests()[1].query("model == 'persistence'")
    assert U.error_scales(p)["shift_df"] == 3 and U.error_scales(p[p["target_ge"] == 13])["shift_df"] == 1


def test_turnout_error_parts_add_to_all_of_it():
    from demo.src.research import shocks
    d = shocks.turnout_decomposition()
    assert np.allclose(d[["pct_national", "pct_state", "pct_seat"]].sum(axis=1), 100)


def test_pact_vote_is_split_by_the_last_result_and_adds_to_100():
    from demo.src.research import pacts as P
    pact = {frozenset(("PH", "BN"))}
    x = P.impute_dun({"PH": 60.0, "PN": 40.0}, {"PH": 40.0, "BN": 20.0, "PN": 40.0}, pact)
    assert x == pytest.approx({"PH": 40.0, "BN": 20.0, "PN": 40.0})
    y = P.impute_dun({"PH": 75.0, "BN": 25.0}, {"PH": 50.0, "BN": 30.0, "PN": 20.0}, pact)  # PN absent, no partner
    assert y == pytest.approx({"PH": 60.0, "BN": 20.0, "PN": 20.0})
    z = {"PH": 50.0, "BN": 30.0, "PN": 20.0}
    assert P.impute_dun(z, z, pact) == pytest.approx(z)  # everyone stood: nothing changes


def test_pacts_are_found_where_they_existed_and_not_where_they_did_not():
    from demo.src.research import pacts as P
    f = P.ge16_pacts()
    pairs = {(r.state, *sorted((r.bloc_a, r.bloc_b))) for r in f[f["pact"]].itertuples()}
    assert ("Selangor", "BN", "PH") in pairs and ("Kedah", "BN", "PH") in pairs
    assert not any(s == "Johor" for s, *_ in pairs) and not any("PN" in p for p in pairs)


def test_transfer_estimate_finds_a_known_answer(monkeypatch):
    from demo.src.research import pacts as P
    rng = np.random.default_rng(0)
    x = rng.dirichlet([4, 4, 4, 1], 600)
    d = pd.DataFrame(x, columns=["PH", "BN", "PN", "OTHER"]).assign(votes23=500, state="S", dun_code=[f"N.{i % 30}" for i in range(600)])
    d["pact"], d["candidate"] = d["PH"] * .9 + d["BN"] * .4 + d["PN"] * .05, np.where(np.arange(600) % 30 < 15, "PH", "BN")
    monkeypatch.setattr(P, "_polling_districts", lambda: d)
    t = P.transfer(20).set_index(["pact_stood_as", "ge15_support"])["to_pact_pct"]
    assert t["PH candidate", "BN"] == pytest.approx(40, abs=1) and t["BN candidate", "PH"] == pytest.approx(90, abs=1)


# ------------------------------------------------------------------ registry of sources
def test_source_registry_records_every_collected_file():
    r = catalogue.source_registry()
    got = r[r["status"] == "collected"]
    assert len(got) > 140 and got[["title", "source_organisation", "licence", "sha256"]].notna().all().all()


# ------------------------------------------------------------------ stored outputs
@needs_run
def test_saved_models_reproduce_the_stored_forecast():
    assert E.verify()["reproduced"].all()


@needs_run
def test_a_tampered_model_file_is_refused(tmp_path, monkeypatch):
    sel = json.loads((E.OUT / "run.json").read_text(encoding="utf-8"))["selected"]["share"]
    for ext in ("joblib", "json"):
        (tmp_path / f"share__{sel}.{ext}").write_bytes((E.TRAINED / f"share__{sel}.{ext}").read_bytes())
    with (tmp_path / f"share__{sel}.joblib").open("ab") as f:
        f.write(b"x")
    monkeypatch.setattr(E, "TRAINED", tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        E.load_model("share", sel)


@needs_run
def test_forecast_table_is_complete_and_traceable():
    s, b = (pd.read_csv(E.OUT / f"ge16_predictions_{n}.csv") for n in ("seats", "blocs"))
    assert len(s) == 222 and np.allclose(b.groupby("code")["pred_share"].sum(), 100)
    for c in ["share_model_id", "winner_model_id", "turnout_model_id", "data_version", "feature_version", "boundary_version", "predicted_at"]:
        assert s[c].notna().all()
    assert ((b["share_lo90"] <= b["pred_share"]) & (b["pred_share"] <= b["share_hi90"])).all()
    assert s["pred_turnout"].between(s["turnout_lo90"], s["turnout_hi90"]).all()


@needs_run
def test_registry_has_all_three_experiments():
    r = E.registry()
    assert {"share", "winner", "turnout"} == set(r["task"]) and {"A", "B", "C"} == set(r["experiment"])
    assert r[["run_id", "data_version", "code_version", "random_seed", "metrics"]].notna().all().all()


@needs_run
def test_explanations_add_up_to_the_models_own_prediction():
    c = pd.read_parquet(E.OUT / "contributions_ge16.parquet")
    assert c["additivity_error"].max() < 0.01


@needs_run
def test_reports_exist():
    assert len(list(C.REPORT_DIR.glob("*.html"))) == 7


# ------------------------------------------------------------------ reruns
# ------------------------------------------------------------------ sitting MPs
from demo.src.research import incumbency as N  # noqa: E402


def test_candidate_ids_are_unique_and_present():
    a = N.id_audit().set_index("check")["found"]
    assert a["Candidates without an ID"] == a["IDs used twice at one election"] == 0


def test_sitting_mp_is_the_latest_winner_including_by_elections():
    now, before = N.sitting_mps(14), loader.load_candidates(13)
    won = before[before["candidate_rank"] == 1].drop_duplicates("code").set_index("code")["candidate_uid"]
    assert now.index.is_unique and len(now) == 222
    changed = {c for c in now.index if now[c] != won[c]}
    assert {"P.067", "P.093"} <= changed and changed <= set(N.by_elections()["code"])  # Kuala Kangsar and Sungai Besar, 2016
    b = N.by_elections()
    for t in B.TARGETS:
        assert not set(N.sitting_mps(t)) & (set(b[b["date"] > C.ELECTION_DATES[t]]["candidate_uid"]) - set(loader.load_candidates(t - 1)["candidate_uid"])
                                            - set(b[b["date"] < C.ELECTION_DATES[t]]["candidate_uid"]))


def test_at_most_one_bloc_fields_the_sitting_mp_and_redrawn_seats_have_none():
    d = N.transition(14)
    assert d.groupby("code")["mp_standing"].sum().max() == 1
    assert not d[d["comparability"].isin(F.NOT_COMPARABLE)]["mp_standing"].any()
    assert "mp_standing" not in F.FEATURES


def test_incumbency_effect_finds_a_known_answer():
    rng = np.random.default_rng(0)
    x = rng.choice([-.5, .5], 400)
    assert abs(N._slope(pd.DataFrame({"x": x, "y": 4 * x + rng.normal(0, 1, 400)})) - 4) < .4


# ------------------------------------------------------------------ model disagreement
from demo.src.research import disagreement as G  # noqa: E402

needs_study = pytest.mark.skipif(not (G.OUT / "run.json").exists(), reason="the disagreement study has not been run")


def test_every_vote_model_belongs_to_one_family():
    assert set(G.FAMILY) == set(M.MODEL_FACTORIES) and len(G.ML) + len(G.SWING) + len(G.REF) == len(M.MODEL_FACTORIES)


def test_a_full_or_absent_swing_is_the_existing_model():
    d = G.future()
    for name in G.SWING:
        assert np.allclose(G.swing_share(d, name, 1), M.make(name).predict(d))
        assert np.allclose(G.swing_share(d, name, 0), M.make("persistence").predict(d))


def test_taking_out_an_input_leaves_the_saved_settings_alone():
    tr = B.training_rows(13)
    for key in ("ridge", "multilevel"):
        m = G.fit(key, tr, drop="lin_state_share")
        assert "lin_state_share" not in (m.fixed if key == "multilevel" else m.features)
    assert "lin_state_share" in F.FEATURES and "lin_state_share" in M.Multilevel.fixed
    assert "lin_state_share" in M.make("ridge").features


def test_a_tie_between_models_is_called_split():
    assert G._consensus(pd.Series(["PH", "PN", "BN"])) == ("Split", 1) and G._consensus(pd.Series(["PH", "PH", "PN"])) == ("PH", 2)


def _evidence(prob, gap, lead, without, be):
    """Invented results in which both families do equally well or badly."""
    mt = pd.DataFrame([{"model": k, "lead": lead if k in G.ML else -lead, "prob_PH_ahead_of_PN": prob, "prob_PN_ahead_of_PH": prob} for k in G.ML + G.SWING] + [{"model": "persistence", "lead": 8}])
    bt = pd.DataFrame([{"model": k, "lead_error": 10} for k in G.ML + G.SWING])
    gp = pd.DataFrame([{"comparison": f"{f} minus repeat last", "measure": "Seats called right (pp)", "target": "All three", "gap": gap, "lo95": gap - 1, "hi95": gap + 1} for f in ("ML", "Swing")])
    return G.evidence(mt, bt, gp, pd.DataFrame({"break_even": [be] * 3}), pd.DataFrame({"feature": ["lin_state_share"] * 9, "lead": [without] * 9}))


def test_the_evidence_tests_treat_both_families_alike_and_can_pass_or_fail():
    good, bad = _evidence(.95, 5, 30, 12, -.1), _evidence(.6, -5, 5, -3, .2)
    assert good["passed"].all() and not bad["passed"].any()
    assert good["claim"].value_counts().nunique() == 1 and set(good["test"].value_counts()) == {2}


@needs_study
def test_the_study_shows_the_existing_forecast_unchanged():
    r = G.load()
    stored = pd.read_csv(E.OUT / "ge16_national.csv").set_index("bloc")["seats"]
    ref = r["models"].set_index("model").loc["persistence"]
    assert all(ref[f"seats_{b}"] == stored[b] for b in G.MAIN)
    p = pd.read_csv(C.OUTPUT_DIR / "projections_all_models.csv").pivot(index="model", columns="bloc", values="projected_seats").fillna(0)
    m = r["models"].set_index("model")
    assert all((m[f"seats_{b}"] == p[b].reindex(m.index)).all() for b in G.MAIN)
    acc = pd.read_csv(E.OUT / "share_metrics.csv").set_index(["target", "model"])["winner_accuracy"]
    b = r["backtests"].set_index(["target", "model"])["winner_accuracy"]
    assert np.allclose(b, acc.reindex(b.index))


@needs_study
def test_study_tables_are_complete_and_add_up():
    r = G.load()
    s, m = r["seats"], r["models"]
    assert s["code"].nunique() == len(s) == 222 and (s["conflict"] == (s["ml_winner"] != s["swing_winner"])).all()
    assert (s["strong_conflict"] <= s["conflict"]).all() and s["disagreement"].between(0, 100).all()
    assert (m[[c for c in m if c.startswith("seats_")]].sum(axis=1) == 222).all()
    assert r["states"]["conflicts"].sum() == r["flips"]["seats"].sum() == s["conflict"].sum()
    pc = r["past_conflicts"]
    assert (pc["agreed"] + pc["conflicts"] == 222).all() and (pc["ml_right"] + pc["swing_right"] + pc["neither_right"] == pc["conflicts"]).all()


@needs_study
def test_study_wording_names_no_likely_winner():
    r = G.load()
    text = " ".join(G.findings(r).values()).lower()
    assert "nan" not in text.split() and not any(w in text for w in ("will win", "likely winner", "favourite", "most models"))
    assert ("enough evidence:" in text) == bool(r["evidence"].groupby("claim")["passed"].all().any())


def test_rounding_noise_does_not_rewrite_a_file_but_a_real_change_does(tmp_path):
    from demo.src import stable
    d = pd.DataFrame({"code": ["P.001", "P.002"], "x": [45.1234, np.nan], "n": [1, 2]})
    for f in (tmp_path / "t.csv", tmp_path / "t.parquet"):
        assert stable.save_table(d, f)
        before = f.read_bytes()
        assert not stable.save_table(d.assign(x=d["x"] + 6e-14), f) and f.read_bytes() == before
        for changed in (d.assign(x=d["x"] + 1e-6), d.assign(x=[45.1234, 0.0]), d.assign(code=["P.001", "P.003"]),
                        d.assign(n=[1, 3]), d.iloc[:1], d.rename(columns={"x": "y"})):
            assert stable.save_table(changed, f)
            assert stable.save_table(d, f)
    f = tmp_path / "t.parquet"
    f.write_bytes(b"damaged")
    assert stable.save_table(d, f) and len(pd.read_parquet(f)) == 2


def test_a_run_keeps_its_name_only_if_code_data_and_scores_all_match(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "OUT", tmp_path)
    monkeypatch.setattr(E, "REGISTRY", tmp_path / "registry.jsonl")
    head, sel = {**E.run_header(), "run_id": "OLD", "timestamp": "then"}, {"share": "persistence"}
    rec = [{"task": "share", "model": "persistence", "metrics": {"mae": 11.2}}]
    now = {**head, "run_id": "NEW", "timestamp": "now"}
    assert E.repeated_run(now, sel, rec) is None  # nothing on file yet
    (tmp_path / "run.json").write_text(json.dumps({**head, "selected": sel, "packages": E.packages(), "boundary_version": E.boundary_version()}))
    E.append_registry(head, rec)
    noisy = [{**rec[0], "metrics": {"mae": 11.2 + 1e-14}}]
    assert E.repeated_run(now, sel, noisy) == head
    assert E.repeated_run({**now, "code_version": "x"}, sel, rec) is None
    assert E.repeated_run({**now, "data_version": "x"}, sel, rec) is None
    assert E.repeated_run(now, {"share": "xgb"}, rec) is None
    assert E.repeated_run(now, sel, [{**rec[0], "metrics": {"mae": 11.3}}]) is None
    assert E.repeated_run(now, sel, []) is None


def test_the_model_card_is_rewritten_only_when_more_than_its_time_changes(tmp_path):
    from demo.src import pipeline
    f = tmp_path / "card.json"
    card = {"mae": 11.2, "run": {"generated_at": "then", "engine_version": "1"}}
    assert pipeline._save_card(card, f)
    assert not pipeline._save_card({**card, "run": {**card["run"], "generated_at": "now"}}, f)
    assert pipeline._save_card({**card, "mae": 11.3}, f)
