# Extra 1 - mean or median? Nine orders at a village shop and one big wedding order
orders = pd.Series([120, 150, 90, 200, 130, 110, 160, 140, 180, 5000])
print("mean:", orders.mean(), "| median:", orders.median())
print("p5-p95:", orders.quantile(0.05), "to", orders.quantile(0.95))

# Extra 2 - the small group trap: 3 of 5 is 60%, 300 of 1000 is 30%
for k, m in [(3, 5), (300, 1000)]:
    lo, hi = wilson(k, m)
    print(f"{k} of {m}: {k / m:.0%} | 95% interval {lo:.0%} to {hi:.0%}")

# Extra 3 - rate or count? A mobile-money shop in two years
shop = pd.DataFrame(
    {"year": [2025, 2026], "customers": [400, 1000], "cancels": [40, 60]}
)
shop["rate_%"] = (shop["cancels"] / shop["customers"] * 100).round(1)
print(shop.to_string(index=False))

# Extra 4 - a confounder in real life: two delivery riders and the weather
runs = pd.DataFrame(
    {
        "rider": ["Anis"] * 2 + ["Babu"] * 2,
        "weather": ["rain", "clear"] * 2,
        "deliveries": [120, 80, 20, 180],
        "late": [48, 4, 9, 10],
    }
)
total = runs.groupby("rider")[["deliveries", "late"]].sum()
print(
    "Late % overall:",
    (total["late"] / total["deliveries"] * 100).round(1).to_dict(),
)
runs["late_%"] = (runs["late"] / runs["deliveries"] * 100).round(1)
print(runs.pivot(index="weather", columns="rider", values="late_%").to_string())

# Extra 5 - draw the project chart: weekday index and monthly revenue
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
idx = wk / wk.mean() * 100
axes[0].bar(
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    idx.values,
    color=["#b6c4d6"] * 4 + ["#b3322b"] + ["#b6c4d6"] * 2,
)
axes[0].axhline(100, color="black", lw=1)
axes[0].set_title("Weekday index (100 = average)", loc="left", fontweight="bold")
axes[1].plot(mon.index.astype(str), mon.values / 1000, marker="o")
axes[1].set_xticks(range(0, len(mon), 3))
axes[1].set_xticklabels(mon.index.astype(str)[::3], rotation=45)
axes[1].set_title("Monthly revenue (thousand BDT)", loc="left", fontweight="bold")
plt.tight_layout()
plt.savefig("output/eda_project.png", dpi=150)
print("Saved: output/eda_project.png")
