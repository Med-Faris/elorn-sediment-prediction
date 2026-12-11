"""The extreme scenarios.

Every scenario starts from the same base climate (bootstrapped real rain) and edits it. Design-storm totals
come from return levels estimated on the real rain; put official Météo-France values in FIXED_TOTALS to use
them instead.

Calendar (UTC, fictitious years): simulation 01/03/2049 -> 31/08/2050. The first six months are a warm-up
(soil, groundwater, sediment store, model input history); the evaluated year is 01/09/2049 -> 31/08/2050.
"""
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from src.scenarios import rainfall as rf

START, END = "2049-03-01 00:00", "2050-08-31 23:00"
EVALUATION_START = "2049-09-01 00:00"
INDEX = pd.date_range(START, END, freq="h")

DESIGN_STORMS = {"P48_T100": (48, 100), "P3_T100": (3, 100), "P24_T10": (24, 10)}   # (hours, return period)
FIXED_TOTALS: dict[str, float] = {}                                                # e.g. {"P48_T100": 120.0}

FUTURE_MONTH_FACTORS = {12: 1.15, 1: 1.15, 2: 1.15, 6: 0.75, 7: 0.75, 8: 0.75}     # to adjust with DRIAS
FUTURE_INTENSIFICATION = 0.20                                                      # ~ +7 %/°C × 3 °C


@dataclass
class Scenario:
    code: str
    name: str
    question: str
    edit: Callable[[pd.Series, dict], pd.Series]       # (base rain, design-storm totals) -> rain
    event: tuple[str, int] | None = None                # (start, hours) of the extreme event
    changes: dict = field(default_factory=dict)


def _s1(p, totals):
    p = rf.scale_months(p, {12: 1.5})
    return rf.insert_storm(p, "2050-01-15 00:00", totals["P48_T100"], 48, peak=0.35)


def _s2(p, totals):
    p = rf.dry_spell(p, "2050-06-15 00:00", "2050-07-15 13:00")
    return rf.insert_storm(p, "2050-07-15 14:00", totals["P3_T100"], 3, peak=0.3, concentration=4.0)


def _s3(p, totals):
    return rf.scale_months(p, {11: 1.6, 12: 1.6, 1: 1.6, 2: 1.6})


def _s4(p, totals):
    return rf.intensify(rf.scale_months(p, FUTURE_MONTH_FACTORS), FUTURE_INTENSIFICATION)


def _s5(p, totals):
    p = rf.scale_months(p, {5: 0.4, 6: 0.4, 7: 0.4, 8: 0.4, 9: 0.4})
    return rf.insert_storm(p, "2049-10-10 00:00", totals["P24_T10"], 24, peak=0.4)


SCENARIOS = [
    Scenario("S0", "Reference (current climate)",
             "Does the generator match the real orders of magnitude? How good are the models outside extremes?",
             lambda p, totals: p),
    Scenario("S1", "100-year winter flood on saturated soils",
             "Do the models follow a flood larger than any in the training data?",
             _s1, ("2050-01-15 00:00", 48), {"December": "x 1.5", "design storm": "48 h, T = 100 years"}),
    Scenario("S2", "100-year summer storm after a dry month",
             "Do the models catch the first flush of a short, intense storm on dry soil?",
             _s2, ("2050-07-15 14:00", 3), {"dry spell": "15/06 - 15/07", "design storm": "3 h, T = 100 years"}),
    Scenario("S3", "Very wet winter (series of storms)",
             "Do the models account for the sediment store running out flood after flood?",
             _s3, None, {"November to February": "x 1.6"}),
    Scenario("S4", "Future climate (end of century, high emissions)",
             "What annual load with wetter winters, drier summers and heavier showers?",
             _s4, None, {"DJF": "x 1.15", "JJA": "x 0.75", "hours > q95": "+20 %"}),
    Scenario("S5", "Long drought then a 10-year autumn flood",
             "After a long dry period, how high is the SSC peak at the first big rain?",
             _s5, ("2049-10-10 00:00", 24), {"May to September": "x 0.4", "design storm": "24 h, T = 10 years"}),
]
BY_CODE = {s.code: s for s in SCENARIOS}


def design_storm_totals(real_rain: pd.Series) -> dict:
    """Total (mm) of each design storm: estimated on the real rain unless given in FIXED_TOTALS."""
    out = {}
    for name, (hours, period) in DESIGN_STORMS.items():
        est = rf.return_level(real_rain, hours, period)
        est["source"] = "fixed" if name in FIXED_TOTALS else f"real rain, {est['method']}"
        est["used_mm"] = FIXED_TOTALS.get(name, est["total_mm"])
        out[name] = est
    return out


def scenario_table() -> pd.DataFrame:
    return pd.DataFrame([{"Code": s.code, "Scenario": s.name, "Question": s.question,
                          "Changes": "; ".join(f"{k}: {v}" for k, v in s.changes.items()) or "none",
                          "Event": f"{s.event[0][:10]}, {s.event[1]} h" if s.event else "-"}
                         for s in SCENARIOS])
