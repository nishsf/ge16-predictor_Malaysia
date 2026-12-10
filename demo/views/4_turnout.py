import altair as alt
import pandas as pd
import streamlit as st

from demo.src import config as C, loader, ui

ui.page_header("Turnout Intelligence",
               "In-person turnout (ballots issued ÷ registered voters, ordinary and early-voting streams) — the one "
               "definition with a valid denominator in every election.")
R = ui.results()
t = loader.seat_turnout()

st.warning("**Postal votes are not turnout observations.** In GE12–GE15, every postal stream (222 per election) has "
           "`voters_total = 0`: the data hold postal ballots issued but no postal electorate. These streams are kept "
           "as postal ballot counts and excluded from turnout. The 8 GE12 walkover seats had no poll, so their "
           "turnout is undefined.", icon="ℹ️")

st.caption("Figures here are in-person turnout, which runs 1–2 points below total turnout: postal voters are counted in "
           "the roll but their ballots are left out. The National and State pages show total turnout.")

valid = t[t["turnout_valid"]]
nat = valid.groupby("ge")[["ballots_inperson", "electorate_inperson"]].sum()
nat["turnout"] = nat["ballots_inperson"] / nat["electorate_inperson"] * 100
post = t.groupby("ge")[["postal_ballots_issued", "postal_streams", "postal_zero_voters_total"]].sum()
cols = st.columns(4)
for col, g in zip(cols, C.ELECTIONS):
    prev = nat["turnout"].get(g - 1)
    col.metric(f"GE{g} in-person turnout", f"{nat.loc[g, 'turnout']:.1f}%",
               None if prev is None else f"{nat.loc[g, 'turnout'] - prev:+.1f} pp", delta_color="off",
               help=f"Electorate (in-person streams): {int(nat.loc[g, 'electorate_inperson']):,}. "
                    f"Postal ballots issued: {int(post.loc[g, 'postal_ballots_issued']):,}.")

c1, c2 = st.columns(2)
with c1:
    st.markdown("##### Seat turnout distribution")
    d = valid.assign(election="GE" + valid["ge"].astype(str))
    ui.chart(alt.Chart(d).mark_boxplot(size=28, color="#257de0", median={"color": "#191919"}).encode(
        x=alt.X("election:N", title=None), y=alt.Y("turnout_inperson:Q", title="Seat turnout (%)", scale=alt.Scale(zero=False)),
        tooltip=["election"]).properties(height=280), width="stretch")
with c2:
    st.markdown("##### State turnout by election")
    s = valid.groupby(["ge", "state"])[["ballots_inperson", "electorate_inperson"]].sum().reset_index()
    s["turnout"] = s["ballots_inperson"] / s["electorate_inperson"] * 100
    s["election"] = "GE" + s["ge"].astype(str)
    ui.chart(alt.Chart(s).mark_rect().encode(
        x=alt.X("election:N", title=None), y=alt.Y("state:N", title=None),
        color=alt.Color("turnout:Q", scale=alt.Scale(scheme="blues"), title="Turnout %"),
        tooltip=["state", "election", alt.Tooltip("turnout:Q", format=".1f")]).properties(height=320),
        width="stretch")

st.markdown("##### Turnout model backtests (held-out elections)")
tm = R["turnout_metrics"].drop(columns="model")
ui.table(tm, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["mae_pp", "bias_pp", "rmse_pp"]})
st.caption("GE15's big drop (automatic voter registration and the voting age lowered to 18 enlarged the roll) is a "
           "structural break no historical model foresaw: see the GE15 bias. Electorate growth is not used as a "
           "feature because the GE16 roll is not in the data.")

st.markdown("##### GE16 turnout forecast by seat (experimental)")
st.caption(f"Model: {R['forecast_meta']['turnout_model_label']}, the lowest mean MAE over the GE14 and GE15 backtests.")
f = R["forecast_seats"][["code", "seat", "state", "pred_turnout", "electorate_inperson"]].merge(
    t[t["ge"] == 15][["code", "turnout_inperson"]].rename(columns={"turnout_inperson": "ge15_turnout"}), on="code")
f["change_pp"] = f["pred_turnout"] - f["ge15_turnout"]
sel = st.multiselect("Filter states", sorted(f["state"].unique()))
ff = f[f["state"].isin(sel)] if sel else f
nat16 = (f["pred_turnout"] * f["electorate_inperson"]).sum() / f["electorate_inperson"].sum()
st.metric("GE16 projected national in-person turnout (GE15 electorate weights)", f"{nat16:.1f}%",
          f"{nat16 - nat.loc[15, 'turnout']:+.1f} pp vs GE15", delta_color="off")
ui.table(ff, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["pred_turnout", "ge15_turnout", "change_pp"]})

with st.expander("Postal ballot counts by election (no electorate denominator)"):
    ui.table(post.reset_index().assign(election=lambda d: "GE" + d["ge"].astype(str)).drop(columns="ge"),
                 hide_index=True, width="stretch")
