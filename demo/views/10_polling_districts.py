import altair as alt
import pandas as pd
import streamlit as st

from demo.src import config as C, loader, local as X, ui

ui.page_header("Polling Districts & Channels", "Official parliamentary results by polling district (daerah mengundi) and channel "
               "(saluran), GE12–GE15.")
seats = loader.load_seats(15).sort_values("code")
c1, c2, c3 = st.columns([1, 1.6, 0.8])
states = sorted(seats["state"].unique())
state = c1.selectbox("State", states, index=states.index("Johor"))
label = c2.selectbox("Constituency", seats[seats["state"] == state]["seat"].tolist())
code = label[:5]
ge = int(c3.selectbox("Election", ["GE15", "GE14", "GE13", "GE12"])[2:])
name = loader.load_seats(ge).set_index("code").loc[code, "seat"]
if name != label:
    st.info(f"At GE{ge} the code {code} was {name[6:]}, which may cover a different area from today's {label[6:]}.")

dm = X.dm_results(ge, code)
if dm.empty or dm["valid_votes"].sum() == 0:
    st.info("This seat was a walkover: no vote was held.")
    st.stop()

tot = dm["valid_votes"].sum()
k = st.columns(4)
k[0].metric("Polling districts", len(dm))
k[1].metric("Most districts led by", dm["leader"].mode()[0], f"{(dm['leader'] == dm['leader'].mode()[0]).sum()} of {len(dm)}",
            delta_color="off", delta_arrow="off")
k[2].metric("Turnout range", f"{dm['turnout'].min():.0f}–{dm['turnout'].max():.0f}%")
k[3].metric("Within 5 pp", int((dm["margin_pp"] < 5).sum()), "districts", delta_color="off", delta_arrow="off")
st.caption(f"Ordinary polling only: {tot:,.0f} votes. Early and postal votes are under Channels. Party shares are withheld where "
           f"fewer than {X.MIN_VOTES} votes were cast.")

t_map, t_tab, t_chg, t_ch = st.tabs(["Map", "Districts", "Change since last election", "Channels"])
shares = [c for c in dm.columns if c.startswith("share_")]
order = dm[shares].mean().sort_values(ascending=False).index.tolist()

with t_map:
    region = C.region_of(state)
    vint = C.DELIMITATION[region][ge]
    gj = ui.local_geojson("dm", region, vint, state, code)
    if gj is None:
        st.info(f"No polling-district boundaries are available for the {vint} boundaries used at GE{ge}.")
    else:
        modes = ["Leading bloc", "Turnout"] + [c[6:] + " share" for c in order[:4]]
        mode = st.radio("Colour by", modes, horizontal=True)
        v = dm.set_index("dm_code").copy()
        if mode == "Leading bloc":
            v["colour"] = v["leader"].map(lambda b: C.bloc_colour(b) if pd.notna(b) else C.UNPROJECTED_COLOUR)
        else:
            col = "turnout" if mode == "Turnout" else f"share_{mode[:-6]}"
            ramp = ["#cfe1f8", "#9dc2f0", "#5f9de8", "#257de0", "#1a5aa3", "#113b6b"]
            lo, hi = v[col].min(), v[col].max()
            v["colour"] = [ramp[min(5, int((x - lo) / max(hi - lo, 1e-9) * 6))] if pd.notna(x) else C.UNPROJECTED_COLOUR for x in v[col]]
        ui.local_map(gj, v, {"leader": "Leader", "leader_share": "Share (%)", "margin_pp": "Margin (pp)", "turnout": "Turnout (%)"})
        if mode == "Leading bloc":
            ui.legend(list(v["leader"].value_counts().index))
        else:
            st.markdown(f"Lightest {lo:.0f}% · darkest {hi:.0f}%")
        missing = len(set(dm["dm_code"]) - {f["properties"]["key"] for f in gj["features"]})
        st.caption("Boundaries from ElectionData.MY, not audited by this project."
                   + (f" {missing} district(s) have no shape and are not drawn." if missing else ""))

with t_tab:
    c = dm.copy()
    avg = (dm[order[0]] * dm["valid_votes"]).sum() / tot if order else 0
    show = c[["dm_code", "dm_name", "dun_code", "leader", "leader_share", "margin_pp"] + order[:5] + ["turnout", "voters_total", "valid_votes"]]
    show = show.rename(columns={"dm_code": "Code", "dm_name": "District", "dun_code": "DUN", "leader": "Leader", "leader_share": "Leader (%)",
                                "margin_pp": "Margin (pp)", "turnout": "Turnout (%)", "voters_total": "Voters", "valid_votes": "Valid votes"}
                       | {s: f"{s[6:]} (%)" for s in order[:5]})
    num = [x for x in show.columns if "(%)" in x or "(pp)" in x]
    ui.table(show, hide_index=True, width="stretch", height=430,
                 column_config={x: st.column_config.NumberColumn(format="%.1f") for x in num})
    st.download_button("Download (CSV)", show.to_csv(index=False).encode("utf-8-sig"), f"{code}_GE{ge}_districts.csv", "text/csv")
    st.markdown("##### Which districts differ most from the seat as a whole?")
    b_ = st.selectbox("Bloc", [s[6:] for s in order[:5]])
    q = dm[["dm_name", f"share_{b_}", "valid_votes"]].dropna().rename(columns={f"share_{b_}": "share"})
    avg = (q["share"] * q["valid_votes"]).sum() / q["valid_votes"].sum()
    q["difference"] = q["share"] - avg
    q = pd.concat([q.nlargest(8, "difference"), q.nsmallest(8, "difference")]).drop_duplicates("dm_name")
    ui.chart(alt.Chart(q).mark_bar(cornerRadiusEnd=3, color=C.bloc_colour(b_)).encode(
        x=alt.X("difference:Q", title=f"{b_} share against the seat's {avg:.1f}% (pp)"),
        y=alt.Y("dm_name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        tooltip=["dm_name", alt.Tooltip("share:Q", format=".1f"), alt.Tooltip("difference:Q", format="+.1f"), "valid_votes"])
        .properties(height=60 + 22 * len(q)), width="stretch")

with t_chg:
    if ge == 12:
        st.info("GE12 is the earliest election in the data.")
    else:
        ok, why = X.dm_comparable(state, ge - 1, ge)
        if not ok:
            st.warning(f"GE{ge - 1} and GE{ge} cannot be compared here. {why}")
        else:
            ch = X.dm_change(code, state, ge - 1, ge)
            n = ch["dm_code"].nunique()
            st.caption(f"{why} {n} of {len(dm)} districts compared.")
            if ch.empty:
                st.info("No comparable votes.")
            else:
                main = ch.groupby("bloc")["share_after"].mean().nlargest(4).index
                m = ch[ch["bloc"].isin(main)]
                ui.chart(alt.Chart(m).mark_boxplot(size=26, rule={"color": "#8c8c8c"}, outliers={"size": 12}).encode(
                    x=alt.X("change_pp:Q", title="Change in vote share (pp)"), y=alt.Y("bloc:N", title=None),
                    color=alt.Color("bloc:N", scale=ui.colour_scale(m["bloc"]), legend=None)).properties(height=70 + 40 * len(main)),
                    width="stretch")
                w = m.pivot_table(index=["dm_code", "dm_name"], columns="bloc", values="change_pp").reset_index().rename(
                    columns={"dm_code": "Code", "dm_name": "District"} | {b: f"{b} (pp)" for b in main})
                ui.table(w, hide_index=True, width="stretch",
                             column_config={x: st.column_config.NumberColumn(format="%+.1f") for x in w.columns if "(pp)" in x})
                st.caption("Each bloc against the earlier vote of the parties that form it. Voters enter and leave the roll between "
                           "elections, so this is change in the district, not people switching.")

with t_ch:
    streams = {"Ordinary polling": "ordinary", "Early voting": "early", "Postal": "postal"}
    s = st.segmented_control("Votes", list(streams), default="Ordinary polling") or "Ordinary polling"
    dmc = None
    if s == "Ordinary polling":
        pick = st.selectbox("Polling district", (dm["dm_code"] + " " + dm["dm_name"]).tolist())
        dmc = pick[:9]
    ch = X.channels(ge, code, dmc, streams[s])
    if ch.empty:
        st.info("None recorded.")
    else:
        sc = [x for x in order if x in ch.columns][:5]
        out = ch[["pm", "saluran"] + sc + ["votes_valid", "votes_rejected", "ballots_issued", "ballots_not_returned", "turnout"]].rename(columns={
            "pm": "Polling station", "saluran": "Channel", "votes_valid": "Valid", "votes_rejected": "Rejected",
            "ballots_issued": "Ballots issued", "ballots_not_returned": "Not returned", "turnout": "Turnout (%)"}
            | {x: f"{x[6:]} (%)" for x in sc})
        ui.table(out, hide_index=True, width="stretch",
                     column_config={x: st.column_config.NumberColumn(format="%.1f") for x in out.columns if "(%)" in x})
        if s == "Postal":
            st.caption("Postal votes have no list of registered voters, so turnout cannot be calculated.")
        st.caption("Channels are never compared between elections: they are re-formed each time. These are official totals and say "
                   "nothing about how any person voted.")
