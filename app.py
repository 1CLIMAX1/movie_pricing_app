import json
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from features import SLOTS, build_features, add_hour

st.set_page_config(page_title="Movie ticket price comparison", page_icon="🎟️", layout="wide")

@st.cache_data
def load():
    d = add_hour(pd.read_csv("data.csv"))
    d["slot"] = d.hour.map(lambda h: next(k for k, (a, b) in SLOTS.items() if a <= h < b))
    return d

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

df, bundle, info = load(), load_model(), json.load(open("model_info.json"))
model, cols = bundle["model"], bundle["columns"]

# ---------------- sidebar: customer filters ----------------
sb = st.sidebar
sb.header("Find a show")
movie = sb.selectbox("Movie", sorted(df.movie.unique()))
date = sb.date_input("Date", pd.Timestamp("2026-11-20"))
slot = sb.selectbox("Time slot", list(SLOTS), index=2)
fmt = sb.selectbox("Format", sorted(df.format.unique()))
seat = sb.selectbox("Seat category", ["Silver", "Gold", "Platinum"], index=1)
budget = sb.slider("Budget per ticket (₹, incl. platform fee)", 100, 1000, 350, 10)
holiday = sb.checkbox("Public holiday")
with sb.expander("Demand assumptions"):
    pop = sb.slider("Movie popularity score", 5.0, 10.0, float(round(df[df.movie == movie].movie_popularity_score.mean(), 2)), 0.05)
    occ = sb.slider("Seat occupancy (%)", 10, 99, 85)
    adv = sb.slider("Booked days in advance", 0, 30, 10)

# ---------------- build one row per theatre x showtime in the slot ----------------
day = pd.Timestamp(date)
weekend = int(day.dayofweek >= 5)
shows = df[df.slot == slot].groupby("showtime")[["is_peak_time", "is_matinee"]].agg(lambda s: int(s.mean() >= .5)).reset_index()
theatres = sorted(df.theatre.unique())
grid = pd.DataFrame([{"theatre": t, "showtime": r.showtime, "is_peak_time": r.is_peak_time, "is_matinee": r.is_matinee}
                     for t in theatres for r in shows.itertuples()])
grid = grid.assign(format=fmt, seat_category=seat, day_of_week=day.day_name(), is_weekend=weekend,
                   is_holiday=int(holiday), movie_popularity_score=pop, advance_booking_days=adv, occupancy_pct=occ)
grid["estimate"] = model.predict(build_features(grid, cols))
est = grid.groupby("theatre").estimate.mean()

# ---------------- rank theatres by the model's estimated price (+ typical fee) ----------------
fee = float(df.platform_fee_inr.median())
out = est.round().rename("Estimated price (₹)").reset_index().rename(columns={"theatre": "Theatre"})
out["Typical fee (₹)"] = fee
out["Estimated total (₹)"] = out["Estimated price (₹)"] + fee
out = out.sort_values("Estimated total (₹)").reset_index(drop=True)
out["More than cheapest (₹)"] = out["Estimated total (₹)"] - out["Estimated total (₹)"].iloc[0]
out["In budget"] = out["Estimated total (₹)"] <= budget

def what_if(theatre, **changes):
    """Re-run the model for one theatre with some inputs changed."""
    g = grid[grid.theatre == theatre].assign(**changes)
    return float(model.predict(build_features(g, cols)).mean())

# ---------------- main page ----------------
st.title("Movie ticket price comparison")
st.warning("Prices are **model estimates trained on synthetic data**, not live listings or real theatre prices. "
           "Fee is a typical value from the data.", icon="⚠️")
st.caption(f"{movie} · {day:%a %d %b %Y} · {slot} · {fmt} · {seat}")

ok = out[out["In budget"]]
if ok.empty:
    st.error(f"No theatre is estimated within ₹{budget}. The lowest estimate is ₹{out['Estimated total (₹)'].min():.0f}. "
             "Raise the budget or try another format or seat category.")
else:
    b = ok.iloc[0]
    st.success(f"Lowest estimated price within budget: **{b.Theatre}** at about ₹{b['Estimated total (₹)']:.0f} "
               f"(₹{b['Estimated price (₹)']:.0f} + ₹{b['Typical fee (₹)']:.0f} fee).")

left, right = st.columns([3, 2])
with left:
    st.dataframe(out.drop(columns="In budget").style.format("{:.0f}", subset=out.columns[1:-1]),
                 hide_index=True, width="stretch")
    fig = go.Figure(go.Bar(x=out.Theatre, y=out["Estimated total (₹)"], marker_color="#F2B134", name="Estimated total"))
    fig.add_hline(y=budget, line_dash="dash", line_color="#EAF0F4", annotation_text="Budget")
    fig.update_layout(height=360, margin=dict(t=30, b=10), yaxis_title="₹ (estimated total)",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("What moves the price")
    imp = pd.Series(info["importance"]).head(8).sort_values()
    f2 = go.Figure(go.Bar(x=imp.values, y=[i.replace("_", " ") for i in imp.index], orientation="h", marker_color="#F2B134"))
    f2.update_layout(height=320, margin=dict(t=10, b=10), xaxis_title="Share of model importance",
                     paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(f2, width="stretch")
    st.caption("These are associations learned from synthetic data, not proof of how any theatre sets prices.")
    st.subheader("Model quality")
    st.dataframe(pd.DataFrame(info["metrics"]).T.rename_axis("Model").reset_index(), hide_index=True, width="stretch")
    st.caption(f"Held-out 20% of {info['rows']:,} synthetic rows. Scores on synthetic data do not show real-world accuracy.")

# ---------------- what-if panel for the cheapest theatre ----------------
st.divider()
best = out.Theatre.iloc[0]
st.subheader(f"What if you change the booking? ({best})")
c1, c2 = st.columns([3, 2])
with c1:
    days = list(range(0, 31, 5))
    f3 = go.Figure(go.Scatter(x=days, y=[what_if(best, advance_booking_days=d) + fee for d in days],
                              mode="lines+markers", line_color="#F2B134"))
    f3.update_layout(height=300, margin=dict(t=10, b=10), xaxis_title="Days booked in advance",
                     yaxis_title="Estimated total (₹)", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(f3, width="stretch")
with c2:
    wd = what_if(best, is_weekend=0, day_of_week="Wednesday") + fee
    we = what_if(best, is_weekend=1, day_of_week="Saturday") + fee
    st.metric("Weekday show (Wed)", f"₹{wd:.0f}")
    st.metric("Weekend show (Sat)", f"₹{we:.0f}", delta=f"{we - wd:+.0f} vs weekday", delta_color="off")
    st.caption("Model estimates with only that input changed. These are patterns in synthetic data, not real pricing rules.")
