import re
import streamlit as st, pandas as pd, numpy as np, plotly.express as px
from models.demand_model import forecast_next_month
from models.maintenance_model import get_risk_ranking

st.set_page_config(page_title="SmartMaintain AI", page_icon="🛠️", layout="wide",
                   initial_sidebar_state="expanded")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px;}
.hero {
    background: linear-gradient(120deg, #0f2a4a 0%, #1f5f8b 55%, #2aa6a0 100%);
    padding: 22px 28px; border-radius: 16px; color: #ffffff; margin-bottom: 14px;
}
.hero h1 {margin: 0; font-size: 2rem; color: #ffffff;}
.hero p {margin: 4px 0 0 0; font-size: 0.98rem; opacity: 0.92; color: #ffffff;}
.hero .tag {
    display: inline-block; margin-top: 10px; padding: 3px 12px; border-radius: 999px;
    background: rgba(255,255,255,0.18); font-size: 0.78rem; color: #ffffff;
}
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.08); border: 1px solid rgba(128,128,128,0.22);
    border-radius: 14px; padding: 14px 18px;
}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.8;}
[data-testid="stMetricValue"] {font-size: 1.7rem; font-weight: 700;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {
    padding: 8px 18px; border-radius: 10px 10px 0 0; font-weight: 600;
}
h3 {margin-top: 0.6rem;}
</style>
""", unsafe_allow_html=True)

COLORS = {"High": "#e5484d", "Medium": "#f5a524", "Low": "#30a46c", "None": "#8b8d98"}
BADGE = {"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🟢 Low", "None": "⚪ None"}
CRIT_W = {"High": 1.0, "Medium": 0.6, "Low": 0.3}


def badge(series):
    return series.astype(str).map(BADGE).fillna(series.astype(str))


def style_fig(fig, height=360):
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2),
                      title_font_size=16)
    return fig


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    risk = get_risk_ranking()
    risk["crit_w"] = risk.criticality.map(CRIT_W)
    # maintenance priority = failure risk blended with production criticality
    risk["maint_score"] = (0.7 * risk.risk_score + 0.3 * risk.crit_w * 100).round(0)

    # work order history summary per machine
    wo = pd.read_csv("data/work_orders.csv")
    bd = (wo[wo.type == "Breakdown"].groupby("machine_id")
          .agg(breakdowns=("wo_id", "count"), last_breakdown_days=("days_ago", "min"))
          .reset_index())
    dt = (wo.groupby("machine_id").downtime_hours.sum()
          .rename("downtime_hours_total").reset_index())
    risk = risk.merge(bd, on="machine_id", how="left").merge(dt, on="machine_id",
                                                            how="left")
    risk["breakdowns"] = risk.breakdowns.fillna(0).astype(int)
    risk["downtime_hours_total"] = risk.downtime_hours_total.fillna(0).astype(int)

    base = forecast_next_month()
    base = base.merge(risk[["machine_id", "risk_score", "criticality", "crit_w"]]
                      .rename(columns={"risk_score": "machine_risk"}),
                      on="machine_id", how="left")
    base["predicted_demand_base"] = base.predicted_demand
    base["lead_time_base"] = base.lead_time_days
    return base, risk, wo


def make_reason(r):
    s = (f"Demand {int(r.predicted_demand)} vs stock {int(r.current_stock)} "
         f"(covers {int(r.days_cover)} days); supplier lead time {int(r.lead_time_days)} days")
    if r.stockout_alert:
        s += "; runs out before delivery"
    s += (f"; machine {r.machine_id} risk {int(r.machine_risk)}, "
          f"{r.criticality} criticality")
    return s


def plan(base, delay, dpct):
    """Apply the what-if scenario and compute alerts, priority and reasons."""
    f = base.copy()
    f["predicted_demand"] = (f.predicted_demand_base * (1 + dpct / 100)).round()
    f["lead_time_days"] = f.lead_time_base + delay
    f["machine_risk"] = f.machine_risk.fillna(0)
    f["shortfall"] = f.predicted_demand - f.current_stock
    f["reorder_qty"] = f.shortfall.clip(lower=0).astype(int)

    # overstock: stock far above predicted demand
    f["overstocked"] = ((f.current_stock > 2.5 * f.predicted_demand.clip(lower=1))
                        & (f.current_stock - f.predicted_demand >= 10))
    f["excess_qty"] = np.where(f.overstocked,
                               (f.current_stock - f.predicted_demand).clip(lower=0),
                               0).astype(int)

    # stock-out alert: stock runs out before a new order could arrive
    daily = f.predicted_demand.clip(lower=0.1) / 30
    f["days_cover"] = (f.current_stock / daily).clip(upper=365).round().astype(int)
    f["stockout_alert"] = f.days_cover < f.lead_time_days
    f["days_short"] = (f.lead_time_days - f.days_cover).clip(lower=0)

    # priority score (0-100): shortfall 35 + lead time 25 + machine risk 25 + criticality 15
    raw = (np.minimum(f.reorder_qty / 10, 1) * 35
           + np.minimum(f.lead_time_days / 30, 1) * 25
           + f.machine_risk / 100 * 25
           + f.crit_w.fillna(0.3) * 15)
    f["priority_score"] = np.where(f.reorder_qty > 0, raw, 0).round(0).astype(int)
    f["urgency"] = np.select(
        [(f.reorder_qty > 0) & (f.priority_score >= 65),
         (f.reorder_qty > 0) & (f.priority_score >= 45),
         (f.reorder_qty > 0)],
        ["High", "Medium", "Low"], default="None")
    f["why"] = f.apply(make_reason, axis=1)
    return f


base, risk, wo = load()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🛠️ SmartMaintain AI")
    st.caption("Spare parts demand and maintenance prioritization")
    st.divider()
    st.markdown("#### 🔑 Assistant")
    key = st.text_input("Gemini API key", type="password",
                        help="Needed only for the AI Assistant tab. "
                             "Without it the assistant answers in offline mode.")
    st.divider()
    st.markdown("#### 🎛️ What-if scenario")
    delay = st.slider("Supplier delay (+ days)", 0, 30, 0,
                      help="Adds days to every supplier lead time.")
    dpct = st.slider("Demand change (%)", -30, 50, 0,
                     help="Raises or lowers predicted demand for every part.")
    if delay or dpct:
        st.warning(f"Scenario active: lead times +{delay} days, demand {dpct:+d}%")
    else:
        st.caption("Baseline: no scenario applied.")
    st.divider()
    st.caption("Demo uses synthetic data.")

parts = plan(base, delay, dpct)
ranked = risk.sort_values("maint_score", ascending=False)

# ------------------------------------------------------------------ header
st.markdown("""
<div class="hero">
  <h1>🛠️ SmartMaintain AI</h1>
  <p>AI-Based Spare Parts Demand and Maintenance Prioritization Planner</p>
  <span class="tag">Synthetic demo data</span>
</div>
""", unsafe_allow_html=True)

if delay or dpct:
    st.info(f"🎛️ Scenario active: supplier lead times +{delay} days, "
            f"demand {dpct:+d}%. All tabs and the assistant use this scenario.")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "📦 Demand and Reorder",
                                  "🔧 Maintenance", "🤖 AI Assistant"])

# ------------------------------------------------------------------ dashboard
with tab1:
    st.markdown("#### Overview")
    o1, o2, o3, o4, o5 = st.columns(5)
    o1.metric("Total spare parts", len(parts))
    o2.metric("Total machines", len(risk))
    o3.metric("Total work orders", len(wo))
    o4.metric("Parts with stock OK",
              int(((parts.reorder_qty == 0) & (~parts.overstocked)).sum()))
    o5.metric("Total units to order", int(parts.reorder_qty.sum()))
    st.markdown("")
    st.markdown("#### Spare parts")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Parts needing reorder", int((parts.reorder_qty > 0).sum()))
    a2.metric("Urgent reorders (High)", int((parts.urgency == "High").sum()))
    a3.metric("Stock-out before delivery", int(parts.stockout_alert.sum()))
    a4.metric("Estimated reorder cost",
              f"Rs {int((parts.reorder_qty * parts.unit_cost).sum()):,}")

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Overstocked parts", int(parts.overstocked.sum()))
    b2.metric("Cash tied in excess stock",
              f"Rs {int((parts.excess_qty * parts.unit_cost).sum()):,}")
    b3.metric("High-risk machines", int((risk.priority == "High").sum()))
    b4.metric("Critical + high-risk machines",
              int(((risk.criticality == "High") & (risk.priority == "High")).sum()))

    st.markdown("")
    left, right = st.columns([2, 1])
    with left:
        top = parts[parts.reorder_qty > 0].sort_values("priority_score",
                                                       ascending=False).head(10)
        fig = px.bar(top, x="part_id", y=["current_stock", "predicted_demand"],
                     barmode="group",
                     color_discrete_sequence=["#1f5f8b", "#f5a524"],
                     labels={"value": "Units", "part_id": "Part", "variable": ""},
                     title="Top 10 priority parts: stock vs predicted demand")
        st.plotly_chart(style_fig(fig), width="stretch")
    with right:
        u = (parts[parts.reorder_qty > 0].groupby("urgency").size()
             .reset_index(name="parts"))
        fig = px.pie(u, names="urgency", values="parts", hole=0.55,
                     color="urgency", color_discrete_map=COLORS,
                     title="Reorders by urgency")
        st.plotly_chart(style_fig(fig), width="stretch")

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Top 5 machines to inspect")
        m5 = ranked.head(5)[["machine_id", "type", "criticality", "risk_score",
                             "top_factor"]].copy()
        m5["criticality"] = badge(m5.criticality)
        st.dataframe(m5, hide_index=True, width="stretch",
                     column_config={"risk_score": st.column_config.ProgressColumn(
                         "Risk score", min_value=0, max_value=100, format="%d")})
    with t2:
        st.markdown("#### Top 5 stock-out alerts")
        s5 = (parts[parts.stockout_alert].sort_values("days_short", ascending=False)
              .head(5)[["part_id", "machine_id", "days_cover", "lead_time_days",
                        "days_short"]])
        st.dataframe(s5, hide_index=True, width="stretch")

# ------------------------------------------------------------------ demand tab
with tab2:
    n_alert = int(parts.stockout_alert.sum())
    if n_alert:
        st.error(f"🚨 {n_alert} parts will run out before a new order can arrive. "
                 "Order these first.")

    st.markdown("### Stock-out alerts")
    st.caption("Days of cover = current stock / daily predicted demand. "
               "An alert means days of cover is shorter than the supplier lead time.")
    alerts = parts[parts.stockout_alert].sort_values("days_short", ascending=False)
    st.dataframe(alerts[["part_id", "machine_id", "current_stock", "predicted_demand",
                         "days_cover", "lead_time_days", "days_short"]],
                 hide_index=True, width="stretch")

    st.markdown("### Reorder recommendations")
    st.caption("Ranked by priority score (0-100): shortfall, supplier lead time, "
               "the machine's failure risk and its production criticality.")
    show = parts[parts.reorder_qty > 0].sort_values("priority_score", ascending=False)
    disp = show[["part_id", "machine_id", "criticality", "machine_risk",
                 "current_stock", "predicted_demand", "reorder_qty",
                 "lead_time_days", "days_cover", "priority_score",
                 "urgency", "why"]].copy()
    disp["criticality"] = badge(disp.criticality)
    disp["urgency"] = badge(disp.urgency)
    st.dataframe(disp, hide_index=True, width="stretch", column_config={
        "machine_risk": st.column_config.ProgressColumn(
            "Machine risk", min_value=0, max_value=100, format="%d"),
        "priority_score": st.column_config.ProgressColumn(
            "Priority score", min_value=0, max_value=100, format="%d"),
        "why": st.column_config.TextColumn("Why", width="large"),
    })
    st.download_button("⬇️ Download procurement report", show.to_csv(index=False),
                       file_name="procurement_report.csv", mime="text/csv")

    st.markdown("### Overstocked parts (do not reorder)")
    over = parts[parts.overstocked].sort_values("excess_qty", ascending=False)
    st.dataframe(over[["part_id", "machine_id", "current_stock", "predicted_demand",
                       "excess_qty", "unit_cost"]], hide_index=True, width="stretch")
    st.download_button("⬇️ Download overstock report", over.to_csv(index=False),
                       file_name="overstock_report.csv", mime="text/csv")

# ------------------------------------------------------------------ maintenance tab
with tab3:
    st.markdown("### Machines ranked by maintenance priority")
    st.caption("Maintenance priority = 70% failure risk + 30% production criticality.")
    rd = ranked[["machine_id", "type", "criticality", "risk_score", "priority",
                 "maint_score", "top_factor", "last_maintenance_days", "breakdowns",
                 "last_breakdown_days"]].copy()
    rd["criticality"] = badge(rd.criticality)
    rd["priority"] = badge(rd.priority)
    st.dataframe(rd, hide_index=True, width="stretch", column_config={
        "risk_score": st.column_config.ProgressColumn(
            "Risk score", min_value=0, max_value=100, format="%d"),
        "maint_score": st.column_config.ProgressColumn(
            "Maintenance priority", min_value=0, max_value=100, format="%d"),
    })

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.histogram(risk, x="risk_score", color="priority", nbins=20,
                           color_discrete_map=COLORS,
                           category_orders={"priority": ["Low", "Medium", "High"]},
                           labels={"risk_score": "Risk score"},
                           title="Risk score distribution")
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        by_type = (risk.groupby(["type", "priority"], observed=True).size()
                   .reset_index(name="machines"))
        fig = px.bar(by_type, x="type", y="machines", color="priority",
                     color_discrete_map=COLORS,
                     category_orders={"priority": ["Low", "Medium", "High"]},
                     title="Machines by type and priority")
        st.plotly_chart(style_fig(fig), width="stretch")
    st.download_button("⬇️ Download maintenance report", ranked.to_csv(index=False),
                       file_name="maintenance_report.csv", mime="text/csv")

    st.markdown("### Work orders")
    w1, w2 = st.columns(2)
    with w1:
        sel = st.selectbox("Work order history for machine", ranked.machine_id.tolist())
        st.dataframe(wo[wo.machine_id == sel][["wo_id", "date", "type",
                                               "downtime_hours", "status",
                                               "description"]],
                     hide_index=True, width="stretch")
    with w2:
        st.markdown("**Open work orders**")
        st.dataframe(wo[wo.status == "Open"][["wo_id", "machine_id", "date", "type",
                                              "downtime_hours", "description"]],
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------ assistant tab
with tab4:
    st.markdown("### Ask the AI assistant")
    st.caption("Plant facts come from your model outputs, work orders and maintenance "
               "manuals. Open **Sources used** to see exactly what the answer is "
               "based on.")

    SUGGESTED = ["Why is machine M-139 high risk?",
                 "What was the last repair on M-139?",
                 "Which parts will run out before delivery?",
                 "Which parts should I order first?",
                 "Which parts are overstocked?",
                 "What should I do about high vibration?"]

    def set_q(text):
        st.session_state["q"] = text

    st.markdown("**Try a question:**")
    row1 = st.columns(3)
    row2 = st.columns(3)
    for i, s in enumerate(SUGGESTED):
        col = row1[i] if i < 3 else row2[i - 3]
        col.button(s, key=f"sq{i}", on_click=set_q, args=(s,), width="stretch")

    q = st.text_input("Your question", key="q",
                      placeholder="Why is machine M-101 high risk?")
    if not key:
        st.caption("No API key entered: the assistant will answer in offline mode.")

    if q.strip().lower().rstrip("!.") in ("hi", "hello", "hey"):
        st.write("Hello! Ask me about machine risk, spare parts or work orders.")
    elif q:
        paras = open("data/manuals.txt", encoding="utf-8").read().split("\n\n")
        ql = q.lower()

        # machine named in the question, if any
        m = re.search(r"M-\d+", q.upper())
        asked = risk[risk.machine_id == m.group()] if m else risk.head(0)

        # what kind of question is it?
        over_question = any(w in ql for w in
                            ["overstock", "excess", "surplus", "too much", "over stock"])
        stockout_question = any(w in ql for w in
                                ["run out", "stock-out", "stockout", "stock out",
                                 "cover", "before delivery", "shortage", "shortfall"])
        wo_question = any(w in ql for w in
                          ["work order", "repair", "breakdown", "downtime", "history"])
        parts_question = (over_question or stockout_question or any(w in ql for w in
                          ["part", "order", "reorder", "stock", "inventory",
                           "demand", "procure", "supplier"]))

        # keywords that steer manual retrieval
        factor_words = {"last_maintenance_days": "maintenance interval inspect serviced",
                        "vibration": "vibration bearing wear",
                        "temperature": "temperature overheating cooling",
                        "age_years": "maintenance interval inspect",
                        "operating_hours": "maintenance interval inspect"}
        extra = factor_words.get(asked.iloc[0].top_factor, "") if len(asked) else ""
        if over_question:
            extra += " overstock overstocked excess policy reorder"
        elif stockout_question:
            extra += " stock-out alert days of cover lead time"
        elif wo_question:
            extra += " work order policy breakdowns root-cause"
        elif parts_question:
            extra += " reordering policy order stock demand lead time criticality"
        if "critical" in ql:
            extra += " criticality policy high-criticality"
        words = set((extra if len(asked) and extra else q + " " + extra).lower().split())
        scored = sorted(paras, key=lambda p: -len(words & set(p.lower().split())))
        manual_ctx = "\n".join(scored[:2])

        pcols = ["part_id", "machine_id", "current_stock", "predicted_demand",
                 "reorder_qty", "lead_time_days", "days_cover", "machine_risk",
                 "criticality", "priority_score", "urgency"]
        urgent = (parts[parts.reorder_qty > 0]
                  .sort_values("priority_score", ascending=False).head(8))
        parts_ctx = urgent[pcols].to_string()
        over = (parts[parts.overstocked]
                .sort_values("excess_qty", ascending=False).head(8))
        over_ctx = over[["part_id", "current_stock", "predicted_demand",
                         "excess_qty", "unit_cost"]].to_string()
        so = parts[parts.stockout_alert].sort_values("days_short", ascending=False).head(8)
        so_cols = ["part_id", "machine_id", "current_stock", "predicted_demand",
                   "days_cover", "lead_time_days", "days_short"]
        so_ctx = so[so_cols].to_string()

        # work order summaries
        wsum = (risk.sort_values("downtime_hours_total", ascending=False).head(8))
        wsum_ctx = wsum[["machine_id", "criticality", "breakdowns", "last_breakdown_days",
                         "downtime_hours_total"]].to_string()
        wopen_ctx = (wo[wo.status == "Open"].head(8)
                     [["wo_id", "machine_id", "date", "type", "downtime_hours"]]
                     .to_string(index=False))

        # for general machine questions, pick machines by the metric asked about
        if len(asked):
            base_m = risk.head(0)
        elif "vibration" in ql:
            base_m = risk.sort_values("vibration", ascending=False).head(8)
        elif "temperature" in ql or "overheat" in ql:
            base_m = risk.sort_values("temperature", ascending=False).head(8)
        elif "maint" in ql or "service" in ql:
            base_m = risk.sort_values("last_maintenance_days", ascending=False).head(8)
        elif "critical" in ql:
            base_m = risk.sort_values("maint_score", ascending=False).head(8)
        else:
            base_m = risk.head(8)
        machine_rows = pd.concat([asked, base_m]).drop_duplicates("machine_id")
        mc = machine_rows[["machine_id", "criticality", "risk_score", "priority",
                           "maint_score", "top_factor", "vibration", "temperature",
                           "last_maintenance_days", "breakdowns",
                           "last_breakdown_days"]].copy()
        mc["last_breakdown_days"] = (mc.last_breakdown_days.astype(object)
                                     .where(mc.last_breakdown_days.notna(), "none"))
        machine_ctx = mc.to_string()

        scenario_note = ""
        if delay or dpct:
            scenario_note = (f"SCENARIO: supplier lead times +{delay} days, "
                             f"demand {dpct:+d}%.\n")

        if over_question and not len(asked):
            data_ctx = ("OVERSTOCKED PARTS (stock above 2.5x predicted demand):\n"
                        + over_ctx)
            fmt = ("Format: 1. One-sentence summary  2. A bullet per part written as "
                   "'P-1091: stock 59, predicted demand 15, excess 44'  "
                   "3. One-sentence recommended action.")
        elif stockout_question and not len(asked):
            data_ctx = (f"TOTAL PARTS THAT RUN OUT BEFORE DELIVERY: "
                        f"{int(parts.stockout_alert.sum())} "
                        "(table shows the 8 with the largest gap)\n" + so_ctx)
            fmt = ("Format: 1. One-sentence summary stating the TOTAL count given "
                   "above and saying the list shows the 8 with the largest gap  "
                   "2. A bullet per part written as "
                   "'P-1040 (machine M-141): stock 8, covers 5 days, lead time 29 "
                   "days, runs out 24 days before delivery'  "
                   "3. One-sentence recommended action.")
        elif wo_question and not len(asked):
            data_ctx = ("MACHINES WITH MOST DOWNTIME:\n" + wsum_ctx
                        + "\n\nOPEN WORK ORDERS:\n" + wopen_ctx)
            fmt = ("Format: 1. One-sentence summary  2. A bullet per machine with "
                   "breakdowns, last breakdown and total downtime hours  "
                   "3. One-sentence recommended action.")
        elif parts_question and not len(asked):
            data_ctx = "PARTS TO REORDER (highest priority score first):\n" + parts_ctx
            fmt = ("Format: 1. One-sentence summary  2. A bullet per part written as "
                   "'P-1040 (machine M-141, criticality Low): order 8, lead time "
                   "29 days, priority score 81'  3. One-sentence recommended action.")
        else:
            data_ctx = ("MACHINES (selected for this question, from all "
                        f"{len(risk)} machines):\n" + machine_ctx)
            if len(asked):
                mid = asked.iloc[0].machine_id
                mp = parts[parts.machine_id == mid]
                mwo = wo[wo.machine_id == mid].head(6)
                data_ctx += "\n\nPARTS OF THIS MACHINE:\n" + mp[pcols].to_string()
                data_ctx += ("\n\nRECENT WORK ORDERS OF THIS MACHINE (newest first):\n"
                             + (mwo[["wo_id", "date", "type", "downtime_hours",
                                     "status"]].to_string(index=False)
                                if len(mwo) else "none"))
            else:
                data_ctx += "\n\nPARTS TO REORDER:\n" + parts_ctx
            if len(asked) and wo_question:
                fmt = ("Format: 1. Most recent work order (id, date, type, downtime "
                       "hours, status)  2. Breakdown count and last breakdown for "
                       "this machine  3. One-sentence recommended action from the "
                       "manual.")
            else:
                fmt = ("Format: 1. Risk summary  2. Why (actual values)  "
                       "3. Recommended action (from the manual).")
        data_ctx = scenario_note + data_ctx

        prompt = ("You are a manufacturing maintenance assistant. Use ONLY the DATA "
                  "and MANUAL below.\n"
                  "Rules:\n"
                  "- Never invent numbers or thresholds. Quote values exactly as given.\n"
                  "- Only say a value exceeds a threshold if the numbers show it does.\n"
                  "- If the question names a machine, answer only about that machine.\n"
                  "- priority_score is 0-100 and combines shortfall, lead time, the "
                  "machine's failure risk and its production criticality.\n"
                  "- days_cover = current stock / daily predicted demand. If days_cover "
                  "is less than lead_time_days the part runs out before a new order "
                  "arrives.\n"
                  "- A work order of type Breakdown is an unplanned stoppage. "
                  "'none' means no record.\n"
                  "- If a SCENARIO line is present, mention that the answer reflects it.\n"
                  "- Answer only what was asked. Do not add unrelated advice.\n"
                  "- If the data does not contain the answer, say so.\n"
                  f"{fmt} Keep it under 120 words.\n\n"
                  f"DATA:\n{data_ctx}\n\nMANUAL:\n{manual_ctx}\n\nQUESTION: {q}")

        # FULL-DATA ASSISTANT: any question can be answered when a key is entered
        if key:
            cols = pcols + ["unit_cost", "excess_qty", "days_short",
                            "stockout_alert", "overstocked"]
            totals = (
                f"machines {len(risk)}, high-risk machines {int((risk.priority == 'High').sum())}, "
                f"parts {len(parts)}, need reorder {int((parts.reorder_qty > 0).sum())}, "
                f"urgent reorders {int((parts.urgency == 'High').sum())}, "
                f"stock-out alerts {int(parts.stockout_alert.sum())}, "
                f"overstocked {int(parts.overstocked.sum())}, work orders {len(wo)}, "
                f"reorder cost Rs {int((parts.reorder_qty * parts.unit_cost).sum())}, "
                f"cash in excess stock Rs {int((parts.excess_qty * parts.unit_cost).sum())}")
            data_ctx = (
                scenario_note + "TOTALS: " + totals
                + "\n\nMACHINES (highest maintenance priority first):\n"
                + risk.sort_values("maint_score", ascending=False)
                  .drop(columns=["crit_w"]).to_csv(index=False)
                + "\nPARTS (highest priority score first):\n"
                + parts.sort_values("priority_score", ascending=False)[cols].to_csv(index=False)
                + "\nWORK ORDERS (newest first):\n"
                + wo.drop(columns=["description"]).to_csv(index=False))
            manual_ctx = "\n".join(paras)
            prompt = (
                "You are a friendly manufacturing maintenance assistant. For facts about "
                "this plant use only the DATA and MANUAL, and never invent numbers. Use "
                "TOTALS for counts. For long lists give the total and show at most 8. If "
                "a SCENARIO line is present, say the answer reflects it. If the data does "
                "not have the answer, say so. You may answer general maintenance questions "
                "from your own knowledge, but start those with 'General knowledge:'. Keep "
                "it under 150 words.\n\n"
                f"DATA:\n{data_ctx}\n\nMANUAL:\n{manual_ctx}\n\nQUESTION: {q}")

        def offline_answer():
            st.info("Offline mode: answer built from model outputs and manuals")
            if len(asked):
                r0 = asked.iloc[0]
                st.write(f"**{r0.machine_id}** has a failure risk score of "
                         f"**{int(r0.risk_score)}** ({r0.priority} priority), "
                         f"production criticality **{r0.criticality}**. "
                         f"Main contributing factor: **{r0.top_factor}**. "
                         f"Vibration {r0.vibration}, temperature {r0.temperature}, "
                         f"last maintenance {int(r0.last_maintenance_days)} days ago, "
                         f"breakdowns on record: {int(r0.breakdowns)}.")
                mp = parts[parts.machine_id == r0.machine_id]
                if len(mp):
                    st.dataframe(mp[pcols], hide_index=True, width="stretch")
                st.dataframe(wo[wo.machine_id == r0.machine_id].head(6)
                             [["wo_id", "date", "type", "downtime_hours", "status"]],
                             hide_index=True, width="stretch")
            elif over_question:
                st.dataframe(over, hide_index=True, width="stretch")
            elif stockout_question:
                st.dataframe(so[so_cols], hide_index=True, width="stretch")
            elif wo_question:
                st.dataframe(wsum[["machine_id", "criticality", "breakdowns",
                                   "last_breakdown_days", "downtime_hours_total"]],
                             hide_index=True, width="stretch")
            elif parts_question:
                st.dataframe(urgent[pcols], hide_index=True, width="stretch")
            st.write("**Relevant maintenance knowledge:**")
            st.text(manual_ctx)

        with st.container(border=True):
            st.markdown(f"**🧑 You:** {q}")
            st.divider()
            if not key:
                offline_answer()
            else:
                try:
                    from google import genai
                    with st.spinner("Thinking..."):
                        client = genai.Client(api_key=key)
                        resp = client.models.generate_content(
                            model="gemini-3.5-flash-lite", contents=prompt)
                    st.markdown("**🤖 Assistant:**")
                    st.markdown(resp.text)
                    with st.expander("📎 Sources used"):
                        st.text(data_ctx + "\n\n" + manual_ctx)
                except Exception as e:
                    st.error(f"Gemini error: {e}")
                    offline_answer()