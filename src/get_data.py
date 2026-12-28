"""
get_data.py — Download the full METABRIC clinical data from cBioPortal and clean it.

    python src/get_data.py

Writes data/processed/clinical_clean.csv: every patient with overall survival.
"""

import json
from pathlib import Path

import pandas as pd
import requests

STUDY = "brca_metabric"
API = f"https://www.cbioportal.org/api/studies/{STUDY}"
RAW = Path("data/raw")
OUT = Path("data/processed/clinical_clean.csv")


def fetch(level: str) -> list:
    """All clinical attributes for one level (PATIENT or SAMPLE)."""
    path = RAW / f"metabric_full_{level}.json"
    if path.exists():
        return json.loads(path.read_text())
    r = requests.get(f"{API}/clinical-data",
                     params={"clinicalDataType": level, "projection": "SUMMARY",
                             "pageSize": 10_000_000, "pageNumber": 0},
                     timeout=300)
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(r.text)
    return r.json()


def to_wide(records: list) -> pd.DataFrame:
    """One row per patient, one column per clinical attribute."""
    return pd.DataFrame(records).pivot_table(
        index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")


def clean(patient: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    df = patient.join(sample[[c for c in sample if c not in patient]])

    def num(col):
        return pd.to_numeric(df[col], errors="coerce")

    def text(col):
        return df[col].str.strip()

    out = pd.DataFrame({
        "os_months": num("OS_MONTHS"),
        "os_event": df["OS_STATUS"].str.startswith("1"),
        "age": num("AGE_AT_DIAGNOSIS"),
        "grade": num("GRADE"),
        "tumor_size": num("TUMOR_SIZE"),
        "lymph_nodes": num("LYMPH_NODES_EXAMINED_POSITIVE"),
        "npi": num("NPI"),
        "subtype": text("CLAUDIN_SUBTYPE"),
        "er": text("ER_STATUS"),
        "her2": text("HER2_STATUS"),
        "pr": text("PR_STATUS"),
        "chemo": text("CHEMOTHERAPY"),
        "hormone_tx": text("HORMONE_THERAPY"),
        "stage": num("TUMOR_STAGE"),
    })
    out = out.dropna(subset=["os_months", "os_event"])
    out["os_event"] = out["os_event"].astype(int)
    return out


def main():
    patient, sample = to_wide(fetch("PATIENT")), to_wide(fetch("SAMPLE"))
    df = clean(patient, sample)
    # Guard against a truncated download: an earlier version of this data stopped at 500 rows
    if len(patient) < 2000:
        raise SystemExit(f"Only {len(patient)} patients downloaded; METABRIC has about 2,500.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT)
    print(f"{len(patient)} patients downloaded, {len(df)} with overall survival -> {OUT}")


if __name__ == "__main__":
    main()
