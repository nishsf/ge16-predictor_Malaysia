import json

import pandas as pd
import streamlit as st

from demo.src import config as C, loader, ui

ui.page_header("Data Reliability", "Validation checks, known anomalies, boundary comparability and provenance.")
R = ui.results()

checks = R["checks"]
n_fail = int((checks["status"] == "FAIL").sum())
a, b, c = st.columns(3)
a.metric("Validation checks passed", f"{int((checks['status'] == 'PASS').sum())}/{len(checks)}",
         f"{int((checks['status'] == 'WARN').sum())} cross-source warnings · {n_fail} failures", delta_color="off",
         delta_arrow="off")
b.metric("Seats per election", "222 × 4")
c.metric("Boundary audits", "Land overlap only", help="Provenance and legal dates are unverified.")
if n_fail:
    st.error(f"{n_fail} validation check(s) failed. See the table below.")

st.markdown("##### Coverage by election")
ui.table(R["coverage"], hide_index=True, width="stretch")

st.markdown("##### Calculation audit (recomputed at run time)")
au = R["audit"]
bad = int((au["status"] != "PASS").sum())
(st.error if bad else st.success)(f"{len(au) - bad} of {len(au)} calculation audits passed.")
ui.table(au, hide_index=True, width="stretch")
st.caption("Each row re-derives a displayed number by an independent route, starting from the raw polling-channel "
           "files where possible, and compares it with what the dashboard shows.")

st.markdown("##### Validation checks (computed at run time on the source files)")
checks = checks.astype({"observed": str, "expected": str})  # mixed types
ui.table(checks, hide_index=True, width="stretch")

st.markdown("##### Known anomalies and how they are handled")
ui.table(pd.DataFrame([
    {"anomaly": "GE12: 8 seats with zero counted votes (walkovers: one candidate)",
     "handling": "Records kept with zero votes and flagged. Not used as vote-share or turnout observations. As "
                 "GE13 features they fall back to state-level lineage share (src_missing = 1)."},
    {"anomaly": "Postal streams with voters_total = 0 (222 per election, GE12–GE15, incl. GE15)",
     "handling": "Excluded from turnout. Postal ballots are kept in vote totals and reported separately."},
    {"anomaly": "Party ≠ coalition (e.g. BERSATU in PH at GE14 and in PN at GE15; GRS candidates stood as BEBAS)",
     "handling": "Bloc defined per election. History rebuilt from party_uid membership (lineage), never by "
                 "renaming coalitions."},
    {"anomaly": "Seat renames at the 2018 Peninsular redelineation (13 P-codes) and P.188 Silam → Lahad Datu",
     "handling": "Keyed on P-code. Comparability classified per transition, not assumed."},
    {"anomaly": "Boundary changes: Peninsular 2018, Sarawak 2015 and Sabah 2019",
     "handling": "Seats sharing under 75% of their land are excluded from training and flagged, and "
                 "metrics are reported by class. Votes are never moved by land area."},
    {"anomaly": "SPR winner table vs processed results: 2 winners listed for GE13 Tuaran and Keningau; small "
                "winner-vote differences in 4 GE12/GE14 seats",
     "handling": "Reported as WARN with the seats named. Processed results are kept, and nothing is corrected "
                 "without the primary source."},
]), hide_index=True, width="stretch")

st.markdown("##### Peninsular 2003→2018 boundary audit (existing project results)")
f = C.BOUNDARY_AUDIT_FACTS
a, b, c, d = st.columns(4)
a.metric("Old not new", f"{f['old_not_new_km2']:.6f} km²")
b.metric("New not old", f"{f['new_not_old_km2']:.6f} km²")
c.metric("Cross-state overlap", f["cross_state_overlap"])
d.metric("National union reconciliation", f["national_union_reconciliation"])
st.caption("Boundary source provenance and legal effective dates: **unverified**. Sabah and Sarawak: only "
           "land overlap has been checked. Full national geographic comparability is not claimed.")
sl = loader.load_boundary_audit_table("state_level_geometry_audit.csv")
if len(sl):
    ui.table(sl, hide_index=True, width="stretch")
    st.caption(f"Sum of state-level old_not_new: {sl['old_not_new_km2'].sum():.3f} km² · new_not_old: "
               f"{sl['new_not_old_km2'].sum():.3f} km² (rounded per state; consistent with the audit totals).")

st.markdown("##### Constituency comparability by transition")
comp = R["comparability"]
piv = comp.pivot_table(index="comparability", columns="transition", values="code", aggfunc="count", fill_value=0)
ui.table(piv, width="stretch")
st.caption(f"Classes use the minimum of (share of old area kept, share of new area "
           f"inherited) for the same P-code: high ≥ {C.OVERLAP_HIGH:.0f}%, moderate ≥ {C.OVERLAP_MODERATE:.0f}%, "
           "low otherwise. This is a screening flag from the existing overlap table, not a vote transfer.")
with st.expander("Seat-level comparability table"):
    ui.table(comp, hide_index=True, width="stretch")

st.markdown("##### Independent cross-check against SPR open-data winner table")
spr = R["spr_crosscheck"]
if len(spr):
    summ = spr.groupby("ge").agg(spr_rows=("code", "size"), winner_votes_match=("votes_match", "sum"),
                                 majority_match=("majority_match", "sum")).reset_index()
    ui.table(summ, hide_index=True, width="stretch")
    mism = spr[~spr["votes_match"] | ~spr["majority_match"]]
    if len(mism):
        with st.expander(f"{len(mism)} rows where votes or majority differ"):
            ui.table(mism[["ge", "kawasan", "winner", "spr_party", "spr_votes", "leading_votes", "spr_majority",
                               "majority"]], hide_index=True, width="stretch")
    st.caption("The SPR file is a manual download (see data/manual_inbox/SOURCES.csv). It lists winners only, and "
               "some seats are missing from it.")
else:
    st.info("SPR winner table not found in data/manual_inbox/spr_results_official.")

st.markdown("##### Source files and provenance (data/raw/_manifest.jsonl)")
man = C.RAW_DIR / "_manifest.jsonl"
if man.exists():
    rows = [json.loads(line) for line in man.read_text(encoding="utf-8").splitlines() if line.strip()]
    mf = pd.DataFrame(rows)
    cols = [c for c in ["source_id", "publisher", "licence", "url", "downloaded_at", "sha256", "bytes", "validation_status"]
            if c in mf.columns]
    ui.table(mf[cols], hide_index=True, width="stretch")
st.caption("Processed GE12–GE15 tables: data/processed/historical/geXX/. Made from the raw files "
           "if missing, and never replaced.")
