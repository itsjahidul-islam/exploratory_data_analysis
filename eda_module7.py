# Cell 7.0 - create the practice data: 1,500 customers of a local broadband provider
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # draw to files; works without a screen
import matplotlib.pyplot as plt
from pathlib import Path

for folder in ("data", "output"):
    Path(folder).mkdir(exist_ok=True)
rng = np.random.default_rng(7)  # fixed seed: identical data for everyone
n = 1500
plan = rng.choice(["Basic", "Standard", "Premium"], n, p=[0.50, 0.35, 0.15])
area = rng.choice(
    ["Town", "Riverside", "Market", "Village"], n, p=[0.35, 0.20, 0.25, 0.20]
)
contract = rng.choice(["monthly", "6-month", "12-month"], n, p=[0.55, 0.25, 0.20])
pay = rng.choice(["bkash", "cash", "card"], n, p=[0.45, 0.40, 0.15])
tenure = np.minimum(rng.exponential(18, n).astype(int) + 1, 60)  # months with us
fee = pd.Series(plan).map({"Basic": 500, "Standard": 800, "Premium": 1200}).values
speed_ratio = np.clip(
    rng.normal(np.where(area == "Village", 0.68, 0.92), 0.10), 0.3, 1.2
)
complaints = rng.poisson(0.4 + 1.4 * (speed_ratio < 0.75))  # last 3 months
support_calls = complaints + rng.poisson(0.8, n)
usage_gb = np.round(
    rng.lognormal(
        np.where(plan == "Premium", 5.6, np.where(plan == "Standard", 5.0, 4.4)),
        0.5,
    ),
    1,
)

logit = (
    -2.6
    + 1.3 * (tenure < 6)
    + 0.45 * np.minimum(complaints, 3)
    + 0.5 * (contract == "monthly")
    - 0.6 * (contract == "12-month")
    + 0.4 * (pay == "cash")
    - 0.4 * (plan == "Premium")
)
churned = rng.random(n) < 1 / (1 + np.exp(-logit))
subs = pd.DataFrame(
    {
        "customer_id": np.arange(1, n + 1),
        "plan": plan,
        "area": area,
        "contract": contract,
        "payment": pay,
        "tenure_months": tenure,
        "monthly_fee": fee,
        "speed_ratio": np.round(speed_ratio, 2),
        "complaints_3m": complaints,
        "support_calls_3m": support_calls,
        "usage_gb": usage_gb,
        "churned": churned.astype(int),
    }
)
subs.loc[[10, 400, 900], "usage_gb"] = [
    -5.0,
    -1.0,
    99999.0,
]  # data problems EDA should catch
subs.loc[rng.choice(n, 25, replace=False), "usage_gb"] = np.nan  # 25 missing
subs.to_csv("data/subscribers.csv", index=False)

# monthly history of the whole business: signups, cancellations, active customers
months = pd.period_range("2025-01", "2026-11", freq="M")
active, rows = 1200, []
for i, m in enumerate(months):
    signups = int(rng.normal(95 + 10 * np.sin(i / 12 * 2 * np.pi), 6))
    rate = 0.016 + (
        0.016 if m >= pd.Period("2026-07") else 0.0
    )  # a price rise in July 2026
    cancels = int(rng.binomial(active, rate))
    active = active + signups - cancels
    rows.append(
        {
            "month": str(m),
            "signups": signups,
            "cancellations": cancels,
            "active_end": active,
        }
    )
pd.DataFrame(rows).to_csv("data/monthly.csv", index=False)
print(
    "customers:",
    len(subs),
    "| overall churn:",
    f"{subs['churned'].mean():.1%}",
    "| monthly rows:",
    len(rows),
)

# Cell 7.1 - the first look: one overview function you can reuse on any table
subs = pd.read_csv("data/subscribers.csv")


def overview(df):
    print(
        "Shape:",
        df.shape,
        "| duplicate rows:",
        int(df.duplicated().sum()),
        "| duplicate ids:",
        int(df["customer_id"].duplicated().sum()),
    )
    info = pd.DataFrame(
        {
            "type": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "distinct": df.nunique(),
        }
    )
    print(info.to_string())
    print("\nNumeric summary:")
    print(
        df.select_dtypes("number")
        .drop(columns=["customer_id"])
        .describe()
        .round(1)
        .T[["min", "25%", "50%", "75%", "max"]]
        .to_string()
    )


overview(subs)
print(
    "\nTarget (what we want to understand): churned =",
    f"{subs['churned'].mean():.1%}",
    f"({int(subs['churned'].sum())} of {len(subs)})",
)

# Cell 7.2 - from a business question to testable hypotheses, with a quick first check of each
clean = subs.copy()
clean.loc[(clean["usage_gb"] < 0) | (clean["usage_gb"] > 5000), "usage_gb"] = (
    np.nan
)  # EDA found these in 7.1

hypotheses = {
    "New customers (tenure < 6 months) churn more": clean["tenure_months"] < 6,
    "Monthly-contract customers churn more": clean["contract"] == "monthly",
    "Customers with 2+ complaints churn more": clean["complaints_3m"] >= 2,
    "Cash payers churn more": clean["payment"] == "cash",
    "Slow connections (speed < 75% of promised) churn more": clean["speed_ratio"]
    < 0.75,
    "Premium customers churn less": clean["plan"] == "Premium",
}
rows = []
for text, mask in hypotheses.items():
    rows.append(
        {
            "hypothesis": text,
            "n_yes": int(mask.sum()),
            "churn_if_yes_%": round(clean.loc[mask, "churned"].mean() * 100, 1),
            "churn_if_no_%": round(clean.loc[~mask, "churned"].mean() * 100, 1),
        }
    )
print(pd.DataFrame(rows).to_string(index=False))
print("\nOverall churn:", f"{clean['churned'].mean():.1%}")

# Cell 7.3 - univariate analysis: one variable at a time
num = ["tenure_months", "monthly_fee", "speed_ratio", "complaints_3m", "usage_gb"]
stats_tbl = pd.DataFrame(
    {
        "mean": clean[num].mean(),
        "median": clean[num].median(),
        "std": clean[num].std(),
        "p5": clean[num].quantile(0.05),
        "p95": clean[num].quantile(0.95),
        "skew": clean[num].skew(),
    }
).round(2)
print(stats_tbl.to_string())
print("\nCategorical columns (share of customers, %):")
for col in ["plan", "area", "contract", "payment"]:
    print(
        f"  {col:<9}",
        (clean[col].value_counts(normalize=True) * 100).round(1).to_dict(),
    )
print(
    "\nComplaints in the last 3 months (count of customers):",
    clean["complaints_3m"].value_counts().sort_index().to_dict(),
)

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
clean["tenure_months"].plot.hist(bins=20, ax=axes[0], title="tenure_months")
clean["speed_ratio"].plot.hist(bins=20, ax=axes[1], title="speed_ratio")
np.log10(clean["usage_gb"].dropna()).plot.hist(
    bins=20, ax=axes[2], title="log10(usage_gb)"
)
plt.tight_layout()
plt.savefig("output/eda_univariate.png", dpi=150)
print("\nSaved: output/eda_univariate.png")


# Cell 7.4 - bivariate analysis: each variable against the target
def rate_by(col, bins=None, labels=None):
    key = (
        pd.cut(clean[col], bins, labels=labels) if bins is not None else clean[col]
    )
    t = clean.groupby(key, observed=True)["churned"].agg(
        customers="count", churn_pct=lambda s: s.mean() * 100
    )
    return t.round(1)


print("Churn by tenure band:")
print(
    rate_by(
        "tenure_months", [0, 5, 11, 23, 60], ["0-5", "6-11", "12-23", "24+"]
    ).to_string()
)
print("\nChurn by contract:")
print(rate_by("contract").to_string())
print("\nChurn by complaints:")
print(
    rate_by("complaints_3m", [-1, 0, 1, 2, 20], ["0", "1", "2", "3+"]).to_string()
)
print("\nChurn by payment:")
print(rate_by("payment").to_string())
print("\nChurn by area:")
print(rate_by("area").to_string())

corr = clean[
    [
        "tenure_months",
        "monthly_fee",
        "speed_ratio",
        "complaints_3m",
        "support_calls_3m",
        "usage_gb",
        "churned",
    ]
].corr(method="spearman")
print("\nSpearman correlation with churn:")
print(corr["churned"].drop("churned").round(2).sort_values().to_string())

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
rate_by("tenure_months", [0, 5, 11, 23, 60], ["0-5", "6-11", "12-23", "24+"])[
    "churn_pct"
].plot.bar(ax=axes[0], title="churn % by tenure band")
rate_by("contract")["churn_pct"].plot.bar(ax=axes[1], title="churn % by contract")
plt.tight_layout()
plt.savefig("output/eda_bivariate.png", dpi=150)

# Cell 7.5 - segmentation: combine two variables, and always show the size of each group
clean["tenure_band"] = pd.cut(
    clean["tenure_months"],
    [0, 5, 11, 23, 60],
    labels=["0-5", "6-11", "12-23", "24+"],
)
two_way = (
    clean.pivot_table(
        index="contract",
        columns="tenure_band",
        values="churned",
        aggfunc="mean",
        observed=True,
    )
    * 100
)
sizes = clean.pivot_table(
    index="contract",
    columns="tenure_band",
    values="churned",
    aggfunc="count",
    observed=True,
)
print("Churn % by contract x tenure band:")
print(two_way.round(1).to_string())
print("\nCustomers in each cell:")
print(sizes.to_string())


def wilson(k, n, z=1.96):
    """95% interval for a proportion (reliable even for small groups)."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


g = (
    clean.groupby(["contract", "tenure_band"], observed=True)["churned"]
    .agg(["sum", "count"])
    .reset_index()
)
g[["low", "high"]] = [wilson(k, m) for k, m in zip(g["sum"], g["count"])]
g["churn_%"] = g["sum"] / g["count"] * 100
g["ci_%"] = (
    g["low"].mul(100).round(0).astype(int).astype(str)
    + "-"
    + g["high"].mul(100).round(0).astype(int).astype(str)
)
print(
    "\nHighest-churn segments with 95% intervals (width shows how much to trust them):"
)
print(
    g.sort_values("churn_%", ascending=False)
    .head(4)[["contract", "tenure_band", "count", "churn_%", "ci_%"]]
    .round(1)
    .to_string(index=False)
)

seg = (clean["contract"] == "monthly") & (clean["tenure_months"] < 12)
print(
    f"\nMonthly contract AND under 12 months: {seg.mean():.0%} of customers but "
    f"{clean.loc[seg, 'churned'].sum() / clean['churned'].sum():.0%} of all churners"
)

# Cell 7.6 - time: trends, smoothing, and finding when something changed
monthly = pd.read_csv("data/monthly.csv")
monthly["cancel_rate_%"] = (
    monthly["cancellations"] / monthly["active_end"].shift(1).fillna(1200) * 100
).round(2)
monthly["cancel_3m_avg"] = monthly["cancel_rate_%"].rolling(3).mean().round(2)
monthly["signups_yoy_%"] = (monthly["signups"].pct_change(12) * 100).round(1)
print(
    monthly[
        [
            "month",
            "signups",
            "cancellations",
            "active_end",
            "cancel_rate_%",
            "cancel_3m_avg",
        ]
    ]
    .tail(8)
    .to_string(index=False)
)

before = monthly.loc[monthly["month"] < "2026-07", "cancel_rate_%"]
after = monthly.loc[monthly["month"] >= "2026-07", "cancel_rate_%"]
print(
    f"\nMonthly cancel rate: {before.mean():.2f}% (Jan 2025 - Jun 2026) vs {after.mean():.2f}% (Jul - Nov 2026)"
)
print(
    "Highest single month before July 2026:",
    before.max(),
    "| lowest since July 2026:",
    after.min(),
)
print(
    "Signups year-over-year, last 3 months:",
    monthly["signups_yoy_%"].tail(3).tolist(),
)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(monthly["month"], monthly["cancel_rate_%"], marker="o", label="monthly")
ax.plot(monthly["month"], monthly["cancel_3m_avg"], label="3-month average")
ax.set_xticks(range(0, len(monthly), 3))
ax.set_xticklabels(monthly["month"][::3], rotation=45)
ax.set_title("Cancellation rate (% of active customers)")
ax.legend()
plt.tight_layout()
plt.savefig("output/eda_trend.png", dpi=150)

# Cell 7.7 - multivariate thinking: is "area" the cause, or something that travels with it?
by_area = (
    clean.groupby("area")["churned"]
    .agg(customers="count", churn_pct=lambda s: s.mean() * 100)
    .round(1)
)
by_area["avg_speed_ratio"] = clean.groupby("area")["speed_ratio"].mean().round(2)
print(by_area.sort_values("churn_pct", ascending=False).to_string())

clean["slow"] = np.where(clean["speed_ratio"] < 0.75, "slow (<75%)", "ok")
print("\nChurn % by area, split by connection quality:")
print(
    (
        clean.pivot_table(
            index="area", columns="slow", values="churned", aggfunc="mean"
        )
        * 100
    )
    .round(1)
    .to_string()
)
print("\nCustomers in each cell:")
print(
    clean.pivot_table(
        index="area", columns="slow", values="churned", aggfunc="count"
    ).to_string()
)

c = (
    clean[["speed_ratio", "complaints_3m", "support_calls_3m", "churned"]]
    .corr(method="spearman")
    .round(2)
)
print("\nCorrelations (Spearman):")
print(c.to_string())
print("\nRed flag check - usage vs plan (a plan should explain usage):")
print(clean.groupby("plan")["usage_gb"].median().round(0).to_dict())

# Cell 7.8 - from patterns to priorities: which finding is worth acting on first?
n_total, churn_total = len(clean), int(clean["churned"].sum())
candidates = {
    "New customer (< 6 months)": clean["tenure_months"] < 6,
    "Monthly contract": clean["contract"] == "monthly",
    "2+ complaints": clean["complaints_3m"] >= 2,
    "Cash payer": clean["payment"] == "cash",
    "Slow connection": clean["speed_ratio"] < 0.75,
}
rows = []
for name, m in candidates.items():
    rate_yes, rate_no = (
        clean.loc[m, "churned"].mean(),
        clean.loc[~m, "churned"].mean(),
    )
    rows.append(
        {
            "factor": name,
            "customers": int(m.sum()),
            "churn_yes_%": round(rate_yes * 100, 1),
            "churn_no_%": round(rate_no * 100, 1),
            "lift": round(rate_yes / rate_no, 2),
            "excess_churners": round((rate_yes - rate_no) * m.sum(), 1),
        }
    )
prio = pd.DataFrame(rows).sort_values("excess_churners", ascending=False)
print(prio.to_string(index=False))
print(
    f"\nTotal churners: {churn_total}. 'excess_churners' = how many fewer would leave if the group churned like the rest."
)
print(
    "Note: factors overlap (a new customer can also be on a monthly contract), so the excess numbers must not be added up."
)


# Cell 7.9 - make the routine repeatable: one function that profiles any table against a yes/no target
def eda_report(df, target, max_levels=6, bins=4, min_group=30):
    lines = [f"Rows: {len(df)} | target '{target}' rate: {df[target].mean():.1%}"]
    lines.append(
        "Missing: "
        + (
            ", ".join(f"{c}={int(v)}" for c, v in df.isna().sum().items() if v)
            or "none"
        )
    )
    findings = []
    for col in df.columns.drop([target, "customer_id"], errors="ignore"):
        s = df[col]
        if s.dtype == object or s.nunique() <= max_levels:
            key = s.astype(str)
        elif pd.api.types.is_numeric_dtype(s):
            key = pd.qcut(s, bins, duplicates="drop").astype(str)
        else:
            continue
        t = df.groupby(key)[target].agg(["count", "mean"])
        t = t[t["count"] >= min_group]
        if len(t) > 1:
            findings.append(
                (
                    t["mean"].max() - t["mean"].min(),
                    col,
                    t["mean"].idxmax(),
                    t["mean"].max(),
                    t["mean"].idxmin(),
                    t["mean"].min(),
                )
            )
    lines.append("Biggest gaps in target rate (highest group vs lowest group):")
    for gap, col, hi_k, hi, lo_k, lo in sorted(findings, reverse=True)[:6]:
        lines.append(f"  {col:<17} {hi_k:>16} {hi:5.1%}  vs  {lo_k:<16} {lo:5.1%}")
    return "\n".join(lines)


report = eda_report(clean.drop(columns=["tenure_band", "slow"]), "churned")
print(report)
Path("output/eda_summary.txt").write_text(report)
print("\nSaved: output/eda_summary.txt")

# Case study - what should the retention team do first, and was the July price rise worth it?
avg_fee = clean["monthly_fee"].mean()
seg = (clean["tenure_months"] < 12) & (clean["contract"] == "monthly")
seg_n, seg_churners = int(seg.sum()), int(clean.loc[seg, "churned"].sum())
print(
    f"Priority group (monthly contract, under 12 months): {seg_n} customers, {seg_churners} churners, "
    f"churn {seg_churners / seg_n:.1%} vs {clean.loc[~seg, 'churned'].mean():.1%} for everyone else"
)

print(
    "\nWhat a retention offer could be worth (ASSUMPTIONS: it prevents 25% / 40% of the churn in the group;"
)
print(
    f"a saved customer pays {avg_fee:,.0f} BDT/month for 12 more months; the offer costs 200 BDT per customer contacted)"
)
for effect in (0.25, 0.40):
    saved = seg_churners * effect
    gain, cost = saved * avg_fee * 12, seg_n * 200
    print(
        f"  prevents {effect:.0%}: saves about {saved:.0f} customers -> revenue {gain:,.0f} BDT - cost {cost:,.0f} BDT"
        f" = net {gain - cost:,.0f} BDT"
    )

# the July 2026 price rise: how many extra customers did it cost us, and what size of rise pays for that?
base_rate = monthly.loc[monthly["month"] < "2026-07", "cancel_rate_%"].mean()
post = monthly[monthly["month"] >= "2026-07"].copy()
post["prev_active"] = monthly["active_end"].shift(1)[post.index]
extra = ((post["cancel_rate_%"] - base_rate) / 100 * post["prev_active"]).sum()
active_now = monthly["active_end"].iloc[-1]
print(
    f"\nExtra cancellations since the July rise (vs the earlier rate of {base_rate:.2f}%/month): about {extra:.0f} customers"
)
print(
    f"A price rise breaks even on monthly revenue once it exceeds {extra / active_now:.1%} (customers lost / customers now)"
)
for rise in (0.05, 0.10, 0.15):
    net = avg_fee * (1 + rise) * (active_now) - avg_fee * (active_now + extra)
    print(
        f"  if the rise was {rise:.0%}: monthly revenue vs no-rise world = {net:,.0f} BDT"
    )

# Project data - two years of daily sales for the shop, with weekday habits, festivals and two odd days
rng2 = np.random.default_rng(77)
days = pd.date_range("2025-01-01", "2026-11-30", freq="D")
weekday_factor = {
    0: 0.95,
    1: 0.90,
    2: 0.95,
    3: 1.10,
    4: 1.25,
    5: 1.00,
    6: 0.90,
}  # Monday = 0 ... Sunday = 6
festival_weeks = [
    ("2025-03-24", "2025-03-31", 1.8),
    ("2025-06-02", "2025-06-07", 1.5),
    ("2026-03-14", "2026-03-20", 1.8),
    ("2026-05-22", "2026-05-27", 1.5),
]  # synthetic festival weeks
level = 2800 * 1.004 ** (np.arange(len(days)) / 30)  # +0.4% per month
revenue = (
    level
    * np.array([weekday_factor[d.weekday()] for d in days])
    * rng2.lognormal(0, 0.12, len(days))
)
for start, end, boost in festival_weeks:
    revenue[(days >= start) & (days <= end)] *= boost
revenue[days == "2025-08-14"] = 0  # a power cut: the shop was closed
revenue[days == "2026-02-09"] *= 3  # one huge bulk order
daily = pd.DataFrame(
    {"date": days.strftime("%Y-%m-%d"), "revenue": revenue.round(0).astype(int)}
)
daily.to_csv("data/daily_sales.csv", index=False)
print(
    "Days:",
    len(daily),
    "| total revenue:",
    f"{daily['revenue'].sum():,}",
    "BDT | first rows:",
    daily["revenue"].head(3).tolist(),
)

# Project solution - EDA of daily sales: habits, trend, festivals, anomalies
daily = pd.read_csv("data/daily_sales.csv", parse_dates=["date"])
daily["weekday"] = daily["date"].dt.day_name()
daily["month"] = daily["date"].dt.to_period("M")
print(
    "Zero-revenue days:",
    daily.loc[daily["revenue"] == 0, "date"].dt.date.astype(str).tolist(),
    "| missing dates:",
    int(len(pd.date_range(daily["date"].min(), daily["date"].max())) - len(daily)),
)

order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
wk = daily.groupby("weekday")["revenue"].median().reindex(order)
print("\nWeekday index (median revenue, 100 = average day):")
print((wk / wk.mean() * 100).round(0).astype(int).to_dict())

mon = daily.groupby("month")["revenue"].sum()
trend = pd.DataFrame({"revenue": mon, "3m_avg": mon.rolling(3).mean().round(0)})
print("\nLast 4 months:")
print(trend.tail(4).astype(int).to_string())
yoy = (mon["2026-01":"2026-11"].values / mon["2025-01":"2025-11"].values - 1) * 100
print(
    f"Year over year, Jan-Nov: average {yoy.mean():+.1f}% (range {yoy.min():+.1f}% to {yoy.max():+.1f}%)"
)

festivals = [
    ("2025-03-24", "2025-03-31"),
    ("2025-06-02", "2025-06-07"),
    ("2026-03-14", "2026-03-20"),
    ("2026-05-22", "2026-05-27"),
]
is_fest = pd.Series(False, index=daily.index)
print("\nFestival uplift (window average vs the 28 days before it):")
for start, end in festivals:
    win = (daily["date"] >= start) & (daily["date"] <= end)
    prior = (daily["date"] < start) & (
        daily["date"] >= pd.Timestamp(start) - pd.Timedelta(days=28)
    )
    is_fest |= win
    print(
        f"  {start} to {end}: {daily.loc[win, 'revenue'].mean() / daily.loc[prior, 'revenue'].mean():.2f}x"
    )

factor = daily.groupby("weekday")["revenue"].transform("median")
baseline = daily["revenue"].rolling(29, center=True, min_periods=14).median()
daily["expected"] = baseline * factor / daily["revenue"].median()
daily["ratio"] = (daily["revenue"] / daily["expected"]).round(2)
odd = daily[~is_fest & ((daily["ratio"] < 0.4) | (daily["ratio"] > 2.2))]
print("\nAnomalies outside festival weeks (revenue / expected):")
print(
    odd[["date", "weekday", "revenue", "ratio"]]
    .assign(date=odd["date"].dt.date)
    .to_string(index=False)
)
