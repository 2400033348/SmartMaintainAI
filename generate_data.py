import numpy as np, pandas as pd, os
rng = np.random.default_rng(42)

machines = pd.DataFrame({
    "machine_id": [f"M-{100+i}" for i in range(50)],
    "type": rng.choice(["CNC", "Press", "Conveyor", "Pump"], 50),
    "age_years": rng.integers(1, 20, 50),
    "operating_hours": rng.integers(2000, 60000, 50),
    "temperature": rng.normal(70, 12, 50).round(1),
    "vibration": rng.normal(4, 1.5, 50).clip(0.5).round(2),
    "last_maintenance_days": rng.integers(5, 400, 50),
})
score = (machines.age_years/20 + machines.vibration/8
         + machines.last_maintenance_days/400 + machines.temperature/120)
machines["failed_recently"] = (score + rng.normal(0, .25, 50) > 1.6).astype(int)

# production criticality (separate generator, so other data stays identical)
crit_rng = np.random.default_rng(7)
machines["criticality"] = crit_rng.choice(["High", "Medium", "Low"], 50,
                                          p=[0.3, 0.4, 0.3])

parts = pd.DataFrame({
    "part_id": [f"P-{1000+i}" for i in range(100)],
    "part_name": [f"Part {i}" for i in range(100)],
    "machine_id": rng.choice(machines.machine_id, 100),
    "current_stock": rng.integers(0, 40, 100),
    "reorder_level": rng.integers(5, 20, 100),
    "lead_time_days": rng.integers(3, 30, 100),
    "unit_cost": rng.integers(200, 20000, 100),
})

# Consumption depends on machine hours and production volume,
# so a model that uses those features can beat a simple average.
rows = []
for _, p in parts.iterrows():
    base = rng.integers(2, 15)
    for m in range(24):
        season = 1 + 0.2*np.sin(m/12*2*np.pi)
        hours = int(rng.integers(300, 700))
        prod = int(rng.integers(80, 160))
        load = (hours/500) * (prod/120)
        rows.append([p.part_id, m+1, int(rng.poisson(base*season*load)), hours, prod])
consumption = pd.DataFrame(rows, columns=["part_id", "month", "units_used",
                                          "machine_hours", "production_units"])

# Realistic stock: tied to each part's recent demand, so only some parts
# are short and about 10% are overstocked (separate generator).
stock_rng = np.random.default_rng(11)
recent = consumption[consumption.month > 21].groupby("part_id")["units_used"].mean()
n = len(parts)
factor = stock_rng.uniform(0.4, 2.0, n)
over_mask = stock_rng.random(n) < 0.10
factor = np.where(over_mask, stock_rng.uniform(3.0, 4.5, n), factor)
parts["current_stock"] = (parts.part_id.map(recent) * factor).round().astype(int)

# Work orders / maintenance history (separate generator).
# Every machine flagged as failed recently gets a recent breakdown.
wo_rng = np.random.default_rng(21)
today = pd.Timestamp("2026-12-14")
wo_types = ["Preventive", "Corrective", "Breakdown"]
wo_notes = {"Preventive": "Routine inspection and lubrication",
            "Corrective": "Part replaced after fault found",
            "Breakdown": "Unplanned stoppage, emergency repair"}
wo_rows = []
for _ in range(150):
    t = str(wo_rng.choice(wo_types, p=[0.5, 0.3, 0.2]))
    wo_rows.append([str(wo_rng.choice(machines.machine_id)), t,
                    int(wo_rng.integers(1, 400))])
for mid in machines[machines.failed_recently == 1].machine_id:
    wo_rows.append([mid, "Breakdown", int(wo_rng.integers(5, 60))])
work_orders = pd.DataFrame(wo_rows, columns=["machine_id", "type", "days_ago"])
work_orders["date"] = (today - pd.to_timedelta(work_orders.days_ago, unit="D")
                       ).dt.strftime("%Y-%m-%d")
dh = {"Preventive": (1, 5), "Corrective": (2, 11), "Breakdown": (6, 49)}
work_orders["downtime_hours"] = [int(wo_rng.integers(*dh[t])) for t in work_orders.type]
work_orders["description"] = work_orders.type.map(wo_notes)
work_orders["status"] = np.where(work_orders.days_ago <= 7, "Open", "Closed")
work_orders = work_orders.sort_values("days_ago").reset_index(drop=True)
work_orders.insert(0, "wo_id", [f"WO-{5000+i}" for i in range(len(work_orders))])

os.makedirs("data", exist_ok=True)
machines.to_csv("data/machines.csv", index=False)
parts.to_csv("data/inventory.csv", index=False)
consumption.to_csv("data/consumption.csv", index=False)
work_orders.to_csv("data/work_orders.csv", index=False)
print("Done:", len(machines), "machines,", len(parts), "parts,",
      len(consumption), "consumption rows,", len(work_orders), "work orders")