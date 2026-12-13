"""Test Geoff Lawton's rule of thumb: every 100 m of elevation gain is like moving
1 degree of latitude farther from the equator, in terms of temperature.

Data: WorldClim 2.1, 10 arc-minute grids. bio_1 = annual mean temperature (C),
elev = elevation (m).

Method
1. Sea-level baseline: for low-lying land (elevation <= 100 m), take the median
   annual mean temperature in each 1-degree latitude band. That gives
   "what temperature do you get at sea level at latitude X".
2. Apply the rule: a cell at latitude L and elevation E gets an "effective
   latitude" of |L| + E/100 (same hemisphere). Its expected temperature is the
   sea-level baseline at that effective latitude.
3. Residual = actual - expected. Red = hotter than the rule predicts,
   blue = colder.
4. Fit the number: replace 100 with k metres per degree and find the k that
   fits best, globally and by latitude band.
"""
import json
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

DATA = "data"
OUT = "out"
SEA_LEVEL_MAX_M = 100
MIN_CELLS_PER_BAND = 20


def load(name):
    with rasterio.open(f"{DATA}/wc2.1_10m_{name}.tif") as src:
        a = src.read(1).astype("float64")
        a[a == src.nodata] = np.nan
        t = src.transform
        lats = t.f + t.e * (np.arange(src.height) + 0.5)
    return a, lats


temp, lats = load("bio_1")
elev, _ = load("elev")
elev = np.where(np.isnan(temp), np.nan, elev)
temp = np.where(np.isnan(elev), np.nan, temp)
lat2d = np.broadcast_to(lats[:, None], temp.shape)
weight = np.cos(np.radians(lat2d))  # grid cells shrink toward the poles
land = ~np.isnan(temp)

# 1. sea-level baseline by signed latitude
centers = np.arange(-89.5, 90.0, 1.0)
base = np.full(centers.shape, np.nan)
low = land & (elev <= SEA_LEVEL_MAX_M)
for i, c in enumerate(centers):
    band = low & (np.abs(lat2d - c) < 0.5)
    if band.sum() >= MIN_CELLS_PER_BAND:
        base[i] = np.median(temp[band])
have = ~np.isnan(base)
# light smoothing so single noisy bands don't drive the map
smooth = np.convolve(np.interp(centers, centers[have], base[have]), np.ones(3) / 3, mode="same")
smooth[~have] = np.nan
cov = {"south": (centers[have].min(), centers[have][centers[have] < 0].max()),
       "north": (centers[have][centers[have] > 0].min(), centers[have].max())}


def baseline_at(signed_lat):
    """Sea-level temperature at a signed latitude; NaN outside the covered range."""
    ok = have.copy()
    out = np.interp(signed_lat, centers[ok], smooth[ok], left=np.nan, right=np.nan)
    lo, hi = centers[ok].min(), centers[ok].max()
    out[(signed_lat < lo) | (signed_lat > hi)] = np.nan
    return out


def residual(k):
    eff = np.sign(lat2d) * (np.abs(lat2d) + elev.clip(min=0) / k)
    return temp - baseline_at(eff)


def wstats(r, mask):
    m = mask & ~np.isnan(r)
    w = weight[m]
    mean = np.average(r[m], weights=w)
    rmse = np.sqrt(np.average(r[m] ** 2, weights=w))
    return mean, rmse, int(m.sum())


# 2-3. Lawton's rule, k = 100
res100 = residual(100.0)
high = land & (elev >= 500)

extent = [-180, 180, lats[-1] - 1 / 12, lats[0] + 1 / 12]
fig, ax = plt.subplots(figsize=(16, 8.4), dpi=120)
ax.set_facecolor("#dfe6ec")
im = ax.imshow(res100, extent=extent, cmap="RdBu_r", norm=TwoSlopeNorm(0, -8, 8),
               interpolation="nearest")
ax.set_ylim(-60, 84)
ax.set_xlim(-180, 180)
ax.set_title("Lawton's rule: 100 m of elevation = 1° of latitude farther from the equator\n"
             "Red = hotter than the rule predicts, blue = colder (annual mean temperature, °C)",
             fontsize=13)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01, extend="both")
cb.set_label("Actual minus predicted (°C)")
fig.tight_layout()
fig.savefig(f"{OUT}/residual_map_k100.png")
plt.close(fig)

# baseline curve, plus how many C one degree of latitude is worth at each latitude
fig, ax1 = plt.subplots(figsize=(10, 5), dpi=120)
ax1.plot(centers, base, ".", color="#999", label="median per 1° band (land ≤ 100 m)")
ax1.plot(centers, smooth, color="#c0392b", label="smoothed baseline")
ax1.set_xlabel("Latitude")
ax1.set_ylabel("Sea-level annual mean temperature (°C)")
ax1.grid(alpha=0.3)
ax1.legend(loc="lower center")
ax1.set_title("Sea-level baseline: annual mean temperature by latitude")
fig.tight_layout()
fig.savefig(f"{OUT}/baseline.png")
plt.close(fig)

# 4. fit k
ks = np.arange(40, 401, 5, dtype=float)
bands = [("tropics 0-23.5", 0, 23.5), ("subtropics 23.5-35", 23.5, 35),
         ("mid-latitudes 35-50", 35, 50), ("high 50-70", 50, 70)]
results = {"rule_k100": {}, "best_k": {}}
curve = []
for k in ks:
    r = residual(k)
    curve.append(wstats(r, high)[1])
curve = np.array(curve)
best_global = ks[np.nanargmin(curve)]

m, rm, n = wstats(res100, high)
results["rule_k100"]["land >= 500 m"] = {"mean_C": round(m, 2), "rmse_C": round(rm, 2), "cells": n}
results["best_k"]["land >= 500 m"] = float(best_global)

band_curves = {}
for name, lo, hi in bands:
    mask = high & (np.abs(lat2d) >= lo) & (np.abs(lat2d) < hi)
    m, rm, n = wstats(res100, mask)
    results["rule_k100"][name] = {"mean_C": round(m, 2), "rmse_C": round(rm, 2), "cells": n}
    c = np.array([wstats(residual(k), mask)[1] for k in ks])
    band_curves[name] = c
    results["best_k"][name] = float(ks[np.nanargmin(c)])

# direct lapse rate for comparison: regress temp on elevation within each latitude band
lapse = {}
for name, lo, hi in bands:
    mask = land & (np.abs(lat2d) >= lo) & (np.abs(lat2d) < hi)
    # remove latitude effect by subtracting the sea-level baseline at the cell's own latitude
    y = (temp - baseline_at(lat2d))[mask]
    x = elev[mask]
    ok = ~np.isnan(y)
    slope = np.polyfit(x[ok], y[ok], 1, w=np.sqrt(weight[mask][ok]))[0]
    lapse[name] = round(slope * 1000, 2)
results["lapse_C_per_km"] = lapse
# what the rule implies: C per degree of latitude at sea level, per 100 m
grad = {}
for name, lo, hi in bands:
    sel = have & (np.abs(centers) >= lo) & (np.abs(centers) < hi)
    g = np.abs(np.gradient(smooth, centers))[sel]
    grad[name] = round(float(np.nanmean(g)) * 10, 2)  # per 1000 m under k=100
results["rule_implied_C_per_km"] = grad

fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
ax.plot(ks, curve, color="k", lw=2, label=f"all land ≥ 500 m (best {best_global:.0f} m)")
for name, c in band_curves.items():
    ax.plot(ks, c, label=f"{name} (best {results['best_k'][name]:.0f} m)")
ax.axvline(100, color="#c0392b", ls="--", label="Lawton: 100 m")
ax.set_xlabel("Metres of elevation per degree of latitude (k)")
ax.set_ylabel("Area-weighted RMS error (°C)")
ax.set_title("Which k fits best?")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fit_k.png")
plt.close(fig)

best = residual(best_global)
fig, ax = plt.subplots(figsize=(16, 8.4), dpi=120)
ax.set_facecolor("#dfe6ec")
im = ax.imshow(best, extent=extent, cmap="RdBu_r", norm=TwoSlopeNorm(0, -8, 8), interpolation="nearest")
ax.set_ylim(-60, 84)
ax.set_title(f"Same map with the best-fit k = {best_global:.0f} m per degree", fontsize=13)
cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01, extend="both")
cb.set_label("Actual minus predicted (°C)")
fig.tight_layout()
fig.savefig(f"{OUT}/residual_map_best.png")
plt.close(fig)

json.dump(results, open(f"{OUT}/results.json", "w"), indent=2)
print(json.dumps(results, indent=2))
