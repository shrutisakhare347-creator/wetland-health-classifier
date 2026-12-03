# eda.py
# Exploratory Data Analysis - creates and saves charts

import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("data/wetland_data.csv")

# --- Chart 1: Class Distribution ---
fig, ax = plt.subplots(figsize=(6, 4))
counts = df["health_class"].value_counts()
colors = ["#2ecc71", "#f39c12", "#e74c3c"]
ax.bar(counts.index, counts.values, color=colors)
ax.set_title("Wetland Health Class Distribution")
ax.set_xlabel("Health Class")
ax.set_ylabel("Count")
for i, v in enumerate(counts.values):
    ax.text(i, v + 10, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("docs/chart1_class_distribution.png")
plt.close()
print("Chart 1 saved!")

# --- Chart 2: Water Quality vs Threat Score ---
fig, ax = plt.subplots(figsize=(7, 5))
colors_map = {"Healthy": "#2ecc71", "At Risk": "#f39c12", "Degraded": "#e74c3c"}
for cls, grp in df.groupby("health_class"):
    ax.scatter(grp["threat_score"], grp["water_quality_index"],
               label=cls, alpha=0.3, s=10, color=colors_map[cls])
ax.set_title("Water Quality Index vs Threat Score")
ax.set_xlabel("Threat Score")
ax.set_ylabel("Water Quality Index")
ax.legend()
plt.tight_layout()
plt.savefig("docs/chart2_wqi_vs_threat.png")
plt.close()
print("Chart 2 saved!")

# --- Chart 3: Average Threat Score by Country ---
fig, ax = plt.subplots(figsize=(10, 5))
country_threat = df.groupby("country")["threat_score"].mean().sort_values(ascending=False)
ax.bar(country_threat.index, country_threat.values, color="#3498db")
ax.set_title("Average Threat Score by Country")
ax.set_xlabel("Country")
ax.set_ylabel("Average Threat Score")
ax.set_xticklabels(country_threat.index, rotation=45, ha="right")
plt.tight_layout()
plt.savefig("docs/chart3_threat_by_country.png")
plt.close()
print("Chart 3 saved!")

print("\nAll charts saved to docs/ folder!")