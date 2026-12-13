# Climate

Using global climate data to verify claims and rules of thumb.

Write-up: https://sqrtnot.github.io/climate.html

## Lawton's altitude rule

Geoff Lawton (after Bill Mollison) teaches that every 100 m of elevation is like moving one degree of latitude farther from the equator. This tests that against WorldClim 2.1 and looks for a better number.

Short version: the altitude side holds up (land cools about 5 C per 1000 m almost everywhere), but a degree of latitude isn't worth a fixed amount of temperature - nearly nothing in the tropics, about 0.7 C outside them. A rule that fits better:

> Measure latitude from the edge of the tropics, not the equator. Every 150 m up is one more degree out.

or, as temperature: about 26 C in the tropics at sea level, minus 0.7 C per degree past the tropic line, minus 5 C per 1000 m.

## Scripts

Run in order after `./get_worldclim.sh`. Each writes maps and JSON to `out/`.

| Script | What it does |
|---|---|
| `lawton_altitude.py` | Lawton's rule against a sea-level baseline, and the best single metres-per-degree number |
| `lat_alt_control.py` | Compares each place with land at the same latitude and elevation |
| `lat_linear_model.py` | Fits temperature vs elevation per 1-degree latitude band; Lawton's rule vs those trends |
| `corrected_rule.py` | One constant cooling rate per km instead of degrees of latitude |
| `tropics_rule.py` | The tropics-based rule of thumb against actual temperatures |

```
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
./get_worldclim.sh
.venv/bin/python lawton_altitude.py
```

## Caveat

WorldClim fills the gaps between weather stations using elevation as one of its inputs, so part of the altitude relationship is built into the grid. A check against station records (`dl_gsotd.sh` pulls NOAA's Global Summary of the Day) is still to do.
