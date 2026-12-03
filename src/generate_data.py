# generate_data.py
# Creates a synthetic wetland dataset with realistic patterns

import pandas as pd
import numpy as np

# Fixed seed so we get the same data every time we run this
np.random.seed(42)

NUM_ROWS = 3000

# --- Country profiles: each country has its own average threat levels ---
country_profiles = {
    "India":       {"agri": 60, "urban": 55, "drainage": 50, "invasive": 40, "climate": 65},
    "Brazil":      {"agri": 55, "urban": 50, "drainage": 60, "invasive": 55, "climate": 50},
    "USA":         {"agri": 50, "urban": 60, "drainage": 45, "invasive": 45, "climate": 40},
    "Australia":   {"agri": 45, "urban": 40, "drainage": 40, "invasive": 60, "climate": 55},
    "Kenya":       {"agri": 50, "urban": 45, "drainage": 55, "invasive": 35, "climate": 60},
    "Indonesia":   {"agri": 55, "urban": 50, "drainage": 65, "invasive": 50, "climate": 55},
    "Germany":     {"agri": 55, "urban": 45, "drainage": 35, "invasive": 30, "climate": 30},
    "China":       {"agri": 60, "urban": 65, "drainage": 55, "invasive": 45, "climate": 50},
    "Canada":      {"agri": 40, "urban": 35, "drainage": 40, "invasive": 35, "climate": 35},
    "Bangladesh":  {"agri": 65, "urban": 60, "drainage": 60, "invasive": 40, "climate": 75},
}

countries = list(country_profiles.keys())

# --- Generate rows ---
records = []

for i in range(NUM_ROWS):
    # Pick a random country and year
    country = np.random.choice(countries)
    year = np.random.randint(2010, 2025)
    profile = country_profiles[country]

    # Year drift: threats increase slightly over time
    drift = (year - 2010) * 0.3

    # Generate each threat factor with noise around the country average
    agri      = np.clip(profile["agri"]     + drift + np.random.normal(0, 10), 0, 100)
    urban     = np.clip(profile["urban"]    + drift + np.random.normal(0, 10), 0, 100)
    drainage  = np.clip(profile["drainage"] + drift + np.random.normal(0, 10), 0, 100)
    invasive  = np.clip(profile["invasive"] + drift + np.random.normal(0, 10), 0, 100)
    climate   = np.clip(profile["climate"]  + drift + np.random.normal(0, 10), 0, 100)

    # Threat score: weighted sum of all threats
    threat_score = (0.30 * agri + 0.25 * urban + 0.20 * drainage +
                    0.10 * invasive + 0.15 * climate)

    # Water Quality Index: hurt by agriculture and urban pressure
    wqi = np.clip(85 - 0.45 * agri - 0.20 * urban - 0.10 * invasive
                  + np.random.normal(0, 5), 0, 100)

    # Wetland area: log-normal (many small, few very large)
    area = np.clip(np.random.lognormal(mean=5, sigma=1.5), 1, 100000)

    # Area bonus: larger wetlands are slightly more resilient
    area_bonus = np.log1p(area) * 0.3

    # Hidden health score used only to create the label
    health_score = (0.55 * wqi + 0.45 * (100 - threat_score)
                    + area_bonus + np.random.normal(0, 3))

    # Label based on health score thresholds
    if health_score >= 52:
        health_class = "Healthy"
    elif health_score >= 38:
        health_class = "At Risk"
    else:
        health_class = "Degraded"

    records.append({
        "wetland_id":           i + 1,
        "country":              country,
        "year":                 year,
        "wetland_area_ha":      round(area, 2),
        "water_quality_index":  round(wqi, 2),
        "agri_runoff":          round(agri, 2),
        "urban_pressure":       round(urban, 2),
        "drainage_conversion":  round(drainage, 2),
        "invasive_species":     round(invasive, 2),
        "climate_water_stress": round(climate, 2),
        "threat_score":         round(threat_score, 2),
        "health_class":         health_class,
    })

# --- Save to CSV ---
df = pd.DataFrame(records)
df.to_csv("data/wetland_data.csv", index=False)

print("Dataset created successfully!")
print(f"Shape: {df.shape}")
print(f"\nClass distribution:\n{df['health_class'].value_counts()}")
print(f"\nFirst 3 rows:\n{df.head(3)}")