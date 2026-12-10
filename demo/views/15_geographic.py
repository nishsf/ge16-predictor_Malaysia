import streamlit as st

from demo.src import config as C, features as F, loader, ui
from demo.src.research import socio_data as D

ui.page_header("Geographic Intelligence", "One map, any measure. Each election is drawn on the boundaries in force at the time.")
NEEDS_PREVIOUS = ("Change in a bloc's share", "Boundary change")
FIXED = {"Living conditions": 15, "GE16 chance of winning": 16, "Model disagreement": 16}
KINDS = ["Winner", "Winning margin", "Turnout", "Vote share of one bloc", *NEEDS_PREVIOUS[:1], *FIXED, NEEDS_PREVIOUS[1]]
c1, c2, c3 = st.columns(3)
kind = c1.selectbox("Measure", KINDS)
ge = FIXED.get(kind) or int(c2.selectbox("Election", [f"GE{g}" for g in ([15, 14, 13] if kind in NEEDS_PREVIOUS else [15, 14, 13, 12])])[2:])
state = c3.selectbox("State", ["Malaysia"] + sorted(loader.load_seats(15)["state"].unique()))
note, leg = "", None


def diverging(x: float, full: float = 20) -> str:
    """Red (loss) to neutral grey to blue (gain)."""
    a = min(abs(x) / full, 1)
    end = (31, 111, 209) if x > 0 else (194, 59, 59)
    return "#%02x%02x%02x" % tuple(int(242 + (e - 242) * a) for e in end)


if kind in ("Winner", "Winning margin"):
    h = ui.history_panel().query("ge == @ge").set_index("code")
    if kind == "Winner":
        v = h.assign(colour=h["winner_bloc"].map(C.bloc_colour), value=h["winner_bloc"])
        leg = list(v["value"].value_counts().index)
    else:
        v, note = h.assign(value=h["margin_pct"]), "Darker = safer. Percentage points. Grey = won unopposed."
elif kind == "Turnout":
    t = loader.seat_total_turnout().query("ge == @ge").set_index("code")
    v, note = t.assign(value=t["turnout_total"]), "All ballots as a share of registered voters, %. Grey = no poll."
elif kind == "Vote share of one bloc":
    r = ui.seat_bloc(ge)
    b = st.selectbox("Bloc", r.groupby("bloc")["votes"].sum().sort_values(ascending=False).index[:10])
    v = r[r["bloc"] == b].set_index("code")
    v, note = v.assign(value=v["share"]), f"{b} share of valid votes, %. Grey = did not stand."
elif kind == "Change in a bloc's share":
    t = ui.swing_table().query("target_ge == @ge and lin_contested == 1")
    b = st.selectbox("Bloc", t.groupby("bloc").size().sort_values(ascending=False).index[:8])
    t = t[(t["bloc"] == b) & ~t["comparability"].isin(F.NOT_COMPARABLE)].set_index("code")
    v = t.assign(value=t["swing_pp"], colour=t["swing_pp"].map(diverging))
    note = (f"Blue = {b}'s member parties gained since the last election, red = lost (full colour at 20 pp). Grey = not comparable, "
            "or they did not stand both times.")
elif kind == "Living conditions":
    x = c2.selectbox("Condition", D.SEAT_VARS, format_func=D.LABEL.get)
    y = max(D.years(x))
    v = D.long_table().query("variable == @x and year == @y").set_index("code")
    note = f"{D.LABEL[x]} ({D.UNIT[x]}), {y}. Source: Department of Statistics Malaysia."
elif kind == "GE16 chance of winning":
    s = ui.research("ge16_predictions_seats").set_index("code")
    v = s.assign(value=s["win_prob"] * 100)
    note = "Simulated chance, %, that the forecast winner wins. Paler = less certain. Experimental."
elif kind == "Model disagreement":
    s = ui.research("model_disagreement").set_index("code")
    v = s.assign(value=s["models"] - s["models_agreeing"])
    note = "Number of models that name a different winner. Darker = more disagreement."
else:
    d = F.comparability_table().query("target_ge == @ge").set_index("code")
    steps = {"same_delimitation": "#dbe9fb", "redelineated_high_area_overlap": "#8fb8ec",
             "redelineated_moderate_area_overlap": "#3f7fd0", "redelineated_low_area_overlap": "#0b3a75"}
    v = d.assign(value=d["comparability"].str.replace("_", " "), colour=d["comparability"].map(steps).fillna("#e0a030"))
    note = ("Darker = more of the seat's land changed since the previous election. Land is a warning sign only; votes are never "
            "moved by area.")

v = v.copy()
if "colour" not in v:
    v["colour"] = ui.shade(v["value"])
ui.choropleth(ge, v, tooltip_cols=("value",), state=None if state == "Malaysia" else state, height=600)
if leg:
    ui.legend(leg)
if note:
    st.caption(note)
out = v.reset_index()[["code", "value"]].dropna()
names = ui.labels_for(out["code"])
out.insert(1, "seat", out["code"].map(names))
if state != "Malaysia":
    out = out[out["code"].isin(loader.load_seats(15).query("state == @state")["code"])]
with st.expander("Table"):
    ui.table(out, hide_index=True, width="stretch")
ui.download(out, "map_values")
st.caption("To go deeper, open the Parliamentary Constituency Explorer, then the DUN Explorer, then Polling Districts & Channels.")
