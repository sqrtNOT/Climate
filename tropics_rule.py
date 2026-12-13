"""The tropics-based rule of thumb, mapped against actual temperatures.

Rule: sea level in the tropics is ~26 C. Outside them, lose 0.7 C per degree
of latitude past the tropic line (23.5), and everywhere lose 5 C per 1000 m.
Equivalently: measure latitude from the edge of the tropics; every 150 m up is
one more degree out.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import lat_linear_model as L

lat = np.abs(L.lat2d)
pred = np.where(L.land, 26 - 0.7 * (np.maximum(lat, 23.5) - 23.5) - 5 * L.E / 1000, np.nan)
L.world(L.temp - pred,
        "Rule of thumb: 26 °C in the tropics, -0.7 °C per degree past the tropic line, -5 °C per 1000 m\n"
        "Red = hotter than the rule predicts, blue = colder (annual mean temperature, °C)",
        "Actual minus rule prediction (°C)", f"{L.OUT}/tropics_rule_map.png")
