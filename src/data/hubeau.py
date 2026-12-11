"""Download the daily flow of the HydroPortail station at Pont ar Bled (J341303001, 260.5 km²).

This is the station HEC-HMS is calibrated on. It is used to check the scale of the Cerema archive flow
(see src.data.flow_scale). Source: Hub'Eau Hydrométrie API, elaborated observations (QmnJ).

Usage: python -m src.data.hubeau
"""
import json
import urllib.parse
import urllib.request

import pandas as pd

from src import paths

API = "https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab"
STATION = "J341303001"


def download(start: str = "2020-01-01") -> pd.DataFrame:
    params = {"code_entite": STATION, "grandeur_hydro_elab": "QmnJ", "date_debut_obs_elab": start,
              "size": 1000, "format": "json"}
    url = API + "?" + urllib.parse.urlencode(params)
    rows = []
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        rows += page["data"]
        url = page.get("next")
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date_obs_elab"]),
        "debit_m3s": df["resultat_obs_elab"] / 1000.0,      # the API returns L/s
        "statut": df["libelle_statut"],
        "qualification": df["libelle_qualification"],
    })
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def main():
    df = download()
    paths.FLOW_PAB_HYDROPORTAIL.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.FLOW_PAB_HYDROPORTAIL, index=False)
    print(f"Wrote {paths.FLOW_PAB_HYDROPORTAIL}: {len(df)} days, {df.date.min().date()} -> {df.date.max().date()}")


if __name__ == "__main__":
    main()
