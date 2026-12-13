"""Control for both latitude and altitude.

Expected temperature for a cell = median annual mean temperature of all land
in the same 1-degree latitude band and the same 100 m elevation band.
Residual = actual - expected. What's left is everything that isn't latitude
or altitude: ocean influence, continental interiors, currents, rain shadows.

Also derives the empirical "metres of elevation per degree of latitude" at each
latitude: (cooling per metre of elevation) / (cooling per degree of latitude at
sea level), both read off the same table.
"""
import json
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

DATA, OUT = "data", "out"
LAT_STEP, ELEV_STEP, MIN_CELLS = 1.0, 100.0, 10


def load(name):
    with rasterio.open(f"{DATA}/wc2.1_10m_{name}.tif") as src:
        a = src.read(1).astype("float64")
        a[a == src.nodata] = np.nan
        t = src.transform
        lats = t.f + t.e * (np.arange(src.height) + 0.5)
    return a, lats


temp, lats = load("bio_1")
elev, _ = load("elev")
land = ~np.isnan(temp) & ~np.isnan(elev)
lat2d = np.broadcast_to(lats[:, None], temp.shape)
weight = np.cos(np.radians(lat2d))
e = elev.clip(min=0)

lat_edges = np.arange(-90, 90 + LAT_STEP, LAT_STEP)
elev_edges = np.arange(0, np.nanmax(e) + ELEV_STEP, ELEV_STEP)
li = np.clip(np.digitize(lat2d, lat_edges) - 1, 0, len(lat_edges) - 2)
ei = np.clip(np.digitize(e, elev_edges) - 1, 0, len(elev_edges) - 2)

# median temperature per (lat band, elevation band)
nl, ne = len(lat_edges) - 1, len(elev_edges) - 1
table = np.full((nl, ne), np.nan)
counts = np.zeros((nl, ne), int)
key = li[land] * ne + ei[land]
vals = temp[land]
order = np.argsort(key, kind="stable")
key, vals = key[order], vals[order]
uniq, start = np.unique(key, return_index=True)
for k, chunk in zip(uniq, np.split(vals, start[1:])):
    counts.flat[k] = len(chunk)
    if len(chunk) >= MIN_CELLS:
        table.flat[k] = np.median(chunk)

# fill gaps inside each latitude row by interpolating along elevation (no extrapolation)
elev_mid = (elev_edges[:-1] + elev_edges[1:]) / 2
filled = table.copy()
for r in range(nl):
    ok = ~np.isnan(table[r])
    if ok.sum() >= 2:
        lo, hi = elev_mid[ok].min(), elev_mid[ok].max()
        row = np.interp(elev_mid, elev_mid[ok], table[r, ok])
        row[(elev_mid < lo) | (elev_mid > hi)] = np.nan
        filled[r] = row

expected = np.full(temp.shape, np.nan)
expected[land] = filled[li[land], ei[land]]
resid = temp - expected
covered = land & ~np.isnan(expected)

extent = [-180, 180, lats[-1] - 1 / 12, lats[0] + 1 / 12]
fig, ax = plt.subplots(figsize=(16, 8.4), dpi=120)
ax.set_facecolor("#dfe6ec")
im = ax.imshow(resid, extent=extent, cmap="RdBu_r", norm=TwoSlopeNorm(0, -8, 8), interpolation="nearest")
ax.set_ylim(-60, 84)
ax.set_title("Controlling for latitude and altitude: compared with land at the same latitude AND elevation\n"
             "Red = hotter than similar places, blue = colder (annual mean temperature, °C)", fontsize=13)
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01, extend="both")
cb.set_label("Actual minus same-latitude, same-elevation median (°C)")
fig.tight_layout(); fig.savefig(f"{OUT}/residual_map_lat_alt.png"); plt.close(fig)

# empirical metres per degree of latitude, by latitude
lat_mid = (lat_edges[:-1] + lat_edges[1:]) / 2
sea = filled[:, 0]  # 0-100 m band = sea-level baseline
HALF = 5  # fit both slopes over a +/-5 degree window, so single noisy bands don't dominate
cool_per_deg = np.full(nl, np.nan)  # cooling per degree moved away from the equator
lapse = np.full(nl, np.nan)         # cooling per metre, 0-2000 m
for r in range(nl):
    w = slice(max(r - HALF, 0), min(r + HALF + 1, nl))
    x, y = lat_mid[w], sea[w]
    ok = ~np.isnan(y)
    if ok.sum() >= 7:
        cool_per_deg[r] = -np.sign(lat_mid[r]) * np.polyfit(x[ok], y[ok], 1)[0]
    sub, cnt = table[w], counts[w]
    xs, ys, ws = [], [], []
    for j in range(sub.shape[0]):
        okj = ~np.isnan(sub[j]) & (elev_mid <= 2000)
        if okj.sum() >= 5:
            xs.append(elev_mid[okj]); ys.append(sub[j, okj] - np.nanmean(sub[j, okj])); ws.append(np.sqrt(cnt[j, okj]))
    if len(xs) >= 5:
        xx, yy, ww = map(np.concatenate, (xs, ys, ws))
        lapse[r] = -np.polyfit(xx - 0, yy, 1, w=ww)[0]
valid = (np.abs(lat_mid) <= 70) & (cool_per_deg > 0.2) & (lapse > 0)
k_lat = np.where(valid, cool_per_deg / np.where(lapse > 0, lapse, np.nan), np.nan)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8), dpi=120, sharex=True)
a1.plot(lat_mid, lapse * 1000, ".-", color="#2c7fb8", label="cooling per km of elevation (0-2000 m)")
a1.plot(lat_mid, cool_per_deg * 10, ".-", color="#d95f0e", label="cooling per 10° of latitude at sea level")
a1.set_ylabel("°C"); a1.grid(alpha=0.3); a1.legend(fontsize=9)
a1.set_title("What the data says, by latitude")
a2.plot(lat_mid, k_lat, ".", color="k")
a2.axhline(100, color="#c0392b", ls="--", label="Lawton: 100 m")
a2.set_ylim(0, 400); a1.set_xlim(-60, 75); a1.set_ylim(-2, 15); a2.set_ylabel("Metres of elevation per degree of latitude")
a2.set_xlabel("Latitude"); a2.grid(alpha=0.3); a2.legend()
a2.text(0, 380, "gap near the equator: sea-level temperature barely changes with latitude there,\n"
        "so no amount of elevation equals 'one degree of latitude'", ha="center", va="top", fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/k_by_latitude.png"); plt.close(fig)

bands = [("tropics", 0, 23.5), ("subtropics", 23.5, 35), ("mid", 35, 50), ("high", 50, 70)]
summary = {}
for name, lo, hi in bands:
    sel = (np.abs(lat_mid) >= lo) & (np.abs(lat_mid) < hi)
    summary[name] = {"median_k_m_per_deg": None if np.all(np.isnan(k_lat[sel])) else round(float(np.nanmedian(k_lat[sel])), 0),
                     "lapse_C_per_km": round(float(np.nanmedian(lapse[sel])) * 1000, 2),
                     "sea_level_C_per_deg": round(float(np.nanmedian(cool_per_deg[sel])), 3)}
m = covered
summary["coverage_pct_of_land"] = round(100 * m.sum() / land.sum(), 1)
summary["residual_rmse_C"] = round(float(np.sqrt(np.average(resid[m] ** 2, weights=weight[m]))), 2)
json.dump(summary, open(f"{OUT}/lat_alt_results.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
