"""All file locations in one place.

Raw data are not part of the repository (see data/README.md). Before running the code, replace every
TO_COMPLETE below with the path of your own file (absolute, or relative to RAW).

Everything the code writes goes to data/clean/, data/scenarios/, models/ or results/, which are git-ignored.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"
CLEAN = DATA / "clean"
SCENARIO_DATA = DATA / "scenarios"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

TO_COMPLETE = "TO_COMPLETE"

# --- raw inputs: to complete ---------------------------------------------------------------------------
# Turbidity, 5 min (xlsx: date in column 1, NTU in column 2)
TURBIDITY_5MIN = RAW / TO_COMPLETE
# Flow at Pont ar Bled, 15 min (csv: date, flow in m3/s)
FLOW_PAB_15MIN = RAW / TO_COMPLETE
# Flow at Pont ar Bled, hourly HydroPortail export (csv), used only by src.benchmark.drennec
FLOW_PAB_HOURLY_2026 = RAW / TO_COMPLETE
# Drennec outflow, hourly (xlsx, sheet "horaire", index column date_utc)
FLOW_DRENNEC = RAW / TO_COMPLETE
# Météo-France hourly files, département 29 (csv.gz, ";" separated, columns NUM_POSTE, AAAAMMJJHH, RR1)
METEOFRANCE_FILES = [RAW / TO_COMPLETE]

# --- written by the code ------------------------------------------------------------
FLOW_PAB_HYDROPORTAIL = RAW / "flow_pab_hydroportail_daily.csv"    # src.data.hubeau
RAINFALL_HOURLY = CLEAN / "rainfall_hourly.csv"                     # src.data.rainfall
HOURLY = CLEAN / "hourly.csv"                                       # src.data.build_dataset
DAILY = CLEAN / "daily.csv"
FLOW_SCALE = CLEAN / "flow_scale.json"                              # src.data.flow_scale
