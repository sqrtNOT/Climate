"""Generalities vs generalities.

For each 1-degree latitude band, fit a straight line
    T = a(lat) + b(lat) * elevation
over all land in that band (area-weighted). a is the sea-level temperature the
band's land implies, b is the band's lapse rate.

Then compare two general models of the same thing:
  - the data's model:  T = a(lat) + b(lat) * E
  - Lawton's rule:     T = a(lat') at sea level, where lat' = |lat| + E/100
                       (same hemisphere), using the same fitted sea-level curve a
Map (Lawton - data) for every land cell: red = the data's general model is
warmer than Lawton predicts there, blue = colder.

Also: the metres-per-degree number the data implies at each latitude,
  k(lat) = (cooling of a per degree away from the equator) / (cooling per metre, -b)
"""
import json
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

DATA, OUT = "data", "out"
MIN_CELLS, MIN_ELEV_SPREAD = 50, 300.0  # need enough cells and relief to fit a slope
SMOOTH = 2  # +/- bands for a light rolling mean of a and b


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
E = elev.clip(min=0)

centers = np.arange(-89.5, 90, 1.0)
a = np.full(centers.shape, np.nan)
b = np.full(centers.shape, np.nan)
r2 = np.full(centers.shape, np.nan)
n = np.zeros(centers.shape, int)
for i, c in enumerate(centers):
    m = land & (np.abs(lat2d - c) < 0.5)
    n[i] = m.sum()
    if n[i] < MIN_CELLS:
        continue
    x, y = E[m], temp[m]
    if np.percentile(x, 95) - np.percentile(x, 5) < MIN_ELEV_SPREAD:
        continue
    bi, ai = np.polyfit(x, y, 1)  # every cell in a 1-degree band has the same area
    a[i], b[i] = ai, bi
    r2[i] = 1 - np.var(y - (ai + bi * x)) / np.var(y)


def roll(v):
    out = np.full_like(v, np.nan)
    for i in range(len(v)):
        w = v[max(i - SMOOTH, 0): i + SMOOTH + 1]
        if np.sum(~np.isnan(w)) >= SMOOTH + 1:
            out[i] = np.nanmean(w)
    out[np.isnan(v)] = np.nan
    return out


a_s, b_s = roll(a), roll(b)
ok = ~np.isnan(a_s)


def a_at(signed_lat):
    v = np.interp(signed_lat, centers[ok], a_s[ok], left=np.nan, right=np.nan)
    v[(signed_lat < centers[ok].min()) | (signed_lat > centers[ok].max())] = np.nan
    return v


def b_at(signed_lat):
    v = np.interp(signed_lat, centers[ok], b_s[ok], left=np.nan, right=np.nan)
    v[(signed_lat < centers[ok].min()) | (signed_lat > centers[ok].max())] = np.nan
    return v


data_model = np.where(land, a_at(lat2d) + b_at(lat2d) * E, np.nan)
lawton = np.where(land, a_at(np.sign(lat2d) * (np.abs(lat2d) + E / 100.0)), np.nan)
diff = data_model - lawton   # + = data's general model warmer than Lawton's
resid = temp - data_model    # what the per-latitude line doesn't explain

extent = [-180, 180, lats[-1] - 1 / 12, lats[0] + 1 / 12]


def world(arr, title, label, path, lim=8):
    fig, ax = plt.subplots(figsize=(16, 8.4), dpi=120)
    ax.set_facecolor("#dfe6ec")
    im = ax.imshow(arr, extent=extent, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
    ax.set_ylim(-60, 84)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01, extend="both")
    cb.set_label(label)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


world(diff,
      "Lawton's rule vs the data's general trend (temperature vs altitude fitted per latitude)\n"
      "Red = the data's trend is warmer than Lawton predicts at that latitude and elevation, blue = colder",
      "Fitted trend minus Lawton prediction (°C)", f"{OUT}/lawton_vs_linear_model.png")
world(resid,
      "What the per-latitude altitude trend doesn't explain\nRed = warmer than the trend, blue = colder",
      "Actual minus fitted trend (°C)", f"{OUT}/residual_linear_model.png")

# implied metres per degree, by latitude
dadl = np.gradient(a_s, centers)
cool_deg = -np.sign(centers) * dadl          # sea-level cooling per degree away from the equator
cool_m = -b_s                                # cooling per metre
k = np.where((cool_deg > 0.2) & (cool_m > 0) & (np.abs(centers) <= 70), cool_deg / cool_m, np.nan)

fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 11), dpi=120, sharex=True)
a1.plot(centers, a, ".", color="#bbb", label="fitted per band")
a1.plot(centers, a_s, color="#c0392b", label="smoothed")
a1.set_ylabel("Sea-level intercept a (°C)"); a1.grid(alpha=0.3); a1.legend(fontsize=8)
a1.set_title("Per-latitude linear fits: T = a + b × elevation")
a2.plot(centers, -b * 1000, ".", color="#bbb")
a2.plot(centers, -b_s * 1000, color="#2c7fb8")
a2.set_ylabel("Cooling per km, −b (°C)"); a2.grid(alpha=0.3); a2.set_ylim(-2, 12)
a3.plot(centers, k, ".", color="k")
a3.axhline(100, color="#c0392b", ls="--", label="Lawton: 100 m")
a3.set_ylim(0, 400); a3.set_ylabel("Metres per degree of latitude")
a3.set_xlabel("Latitude"); a3.grid(alpha=0.3); a3.legend()
a3.set_xlim(-60, 75)
fig.tight_layout(); fig.savefig(f"{OUT}/linear_fits_by_latitude.png"); plt.close(fig)

w = np.cos(np.radians(lat2d))
bands = [("tropics", 0, 23.5), ("subtropics", 23.5, 35), ("mid", 35, 50), ("high", 50, 70)]
summary = {}
for name, lo, hi in bands:
    sel = (np.abs(centers) >= lo) & (np.abs(centers) < hi)
    cm = land & (np.abs(lat2d) >= lo) & (np.abs(lat2d) < hi) & (E >= 500) & ~np.isnan(diff)
    summary[name] = {
        "cooling_C_per_km": round(float(np.nanmedian(cool_m[sel])) * 1000, 2),
        "sea_level_cooling_C_per_deg": round(float(np.nanmedian(cool_deg[sel])), 3),
        "implied_m_per_deg": None if np.all(np.isnan(k[sel])) else round(float(np.nanmedian(k[sel]))),
        "median_r2": round(float(np.nanmedian(r2[sel])), 2),
        "trend_minus_lawton_C_above_500m": round(float(np.average(diff[cm], weights=w[cm])), 2),
    }
m = land & ~np.isnan(resid)
summary["residual_rmse_C"] = round(float(np.sqrt(np.average(resid[m] ** 2, weights=w[m]))), 2)
json.dump(summary, open(f"{OUT}/linear_model_results.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
