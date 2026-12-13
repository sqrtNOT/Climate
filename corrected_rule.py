"""Correct the latitude-shaped bias in Lawton's rule.

Lawton's rule converts elevation into degrees of latitude. Sea-level temperature
is nearly flat across the tropics and steep in the subtropics, so the same
"degrees of latitude" means almost no cooling near the equator and a lot of
cooling at 30-45 degrees. That is the equator-blue / rest-red pattern.

Fix: convert elevation into temperature instead. One constant c (C per km),
fitted globally, applied to the same sea-level curve a(lat):
    T = a(lat) - c * E
Then compare against the per-latitude trend, exactly like the Lawton map.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import lat_linear_model as L  # reuses the per-latitude fits (re-runs that script's outputs too)

land, E, lat2d, w = L.land, L.E, L.lat2d, L.w
a_here = L.a_at(lat2d)
trend = L.data_model
high = land & (E >= 500) & ~np.isnan(trend) & (np.abs(lat2d) <= 70)  # Antarctica and Greenland ice caps would dominate the fit

# best single c against the per-latitude trend on land >= 500 m (weighted least squares, closed form)
x = (E[high] / 1000.0)
y = (a_here[high] - trend[high])          # how much the trend cools below sea level
c = float(np.sum(w[high] * x * y) / np.sum(w[high] * x * x))
# and against the raw data, for comparison
yr = a_here[high] - L.temp[high]
c_raw = float(np.sum(w[high] * x * yr) / np.sum(w[high] * x * x))

corrected = np.where(land, a_here - c * E / 1000.0, np.nan)
diff_c = trend - corrected

L.world(diff_c,
        f"Corrected rule: subtract {c:.1f} °C per 1000 m (one number everywhere) vs the data's per-latitude trend\n"
        "Red = trend warmer than the corrected rule, blue = colder. Same colour scale as the Lawton map",
        "Fitted trend minus corrected-rule prediction (°C)", f"{L.OUT}/corrected_rule_vs_linear_model.png")

bands = [("tropics", 0, 23.5), ("subtropics", 23.5, 35), ("mid", 35, 50), ("high", 50, 70)]
out = {"c_C_per_km_vs_trend": round(c, 2), "c_C_per_km_vs_raw": round(c_raw, 2), "bands_above_500m": {}}
for name, lo, hi in bands:
    m = high & (np.abs(lat2d) >= lo) & (np.abs(lat2d) < hi)
    law = (trend - L.lawton)[m]
    cor = diff_c[m]
    ok = ~np.isnan(law)
    out["bands_above_500m"][name] = {
        "lawton_bias_C": round(float(np.average(law[ok], weights=w[m][ok])), 2),
        "corrected_bias_C": round(float(np.average(cor, weights=w[m])), 2),
        "lawton_rms_C": round(float(np.sqrt(np.average(law[ok] ** 2, weights=w[m][ok]))), 2),
        "corrected_rms_C": round(float(np.sqrt(np.average(cor ** 2, weights=w[m]))), 2),
    }
# actual temperatures, not just the trend
for nm, pred in (("lawton", L.lawton), ("corrected", corrected)):
    r = (L.temp - pred)[high]
    ok = ~np.isnan(r)
    out[f"rms_vs_actual_above_500m_{nm}"] = round(float(np.sqrt(np.average(r[ok] ** 2, weights=w[high][ok]))), 2)
json.dump(out, open(f"{L.OUT}/corrected_rule_results.json", "w"), indent=2)
print(json.dumps(out, indent=2))
