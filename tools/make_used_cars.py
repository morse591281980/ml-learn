"""Generate data/used_cars.csv: a simulated used-car dataset for teaching.

The prices follow a simple, realistic rule (brand price when new, depreciation with
kilometres and age, automatic gearbox and fuel effects, plus random noise). The data
is made up: it is not scraped from real adverts.

    python tools/make_used_cars.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
BRANDS = {"Skoda": 25000, "Toyota": 26000, "Ford": 24000, "Volkswagen": 29000, "BMW": 44000, "Mercedes-Benz": 47000}
FUEL = {"petrol": 1.00, "diesel": 1.04, "hybrid": 1.10}
rows = []
for i in range(1000):
    brand = rng.choice(list(BRANDS))
    year = int(rng.integers(2008, 2025))
    age = 2025 - year
    km = max(1000, rng.lognormal(np.log(max(age, 0.5) * 14000), 0.3))
    km = int(round(km / 500) * 500)
    fuel = rng.choice(list(FUEL), p=[0.55, 0.3, 0.15])
    gearbox = rng.choice(["manual", "automatic"], p=[0.6, 0.4])
    price = BRANDS[brand] * (0.15 + 0.85 * np.exp(-km / 110000)) * 0.97 ** age
    price *= FUEL[fuel] * (1.06 if gearbox == "automatic" else 1.0) * rng.normal(1, 0.06)
    rows.append(dict(brand=brand, model_year=year, km=km, fuel=fuel, gearbox=gearbox, price_eur=int(round(price / 50) * 50)))
df = pd.DataFrame(rows)
out = Path(__file__).resolve().parents[1] / "data" / "used_cars.csv"
df.to_csv(out, index=False)
print(df.head(), len(df), sep="\n")
