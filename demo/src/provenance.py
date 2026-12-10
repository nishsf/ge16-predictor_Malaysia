"""Identify exactly which inputs and which model produced a run."""
from __future__ import annotations

import hashlib

import pandas as pd

from . import config as C


def input_files() -> list:
    files = sorted(C.HIST_DIR.glob("ge1[2-5]/*_parliament_*.csv"))
    files += sorted(C.RAW_DIR.glob("saluran_stats_ge*/*/*.parquet"))
    files.append(C.BOUNDARY_AUDIT_DIR / "peninsular_2003_to_2018_overlap.csv")
    return files


def data_fingerprint() -> str:
    """Short SHA-256 over the model's input files. It changes if any input changes."""
    h = hashlib.sha256()
    for f in input_files():
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def run_meta(selected: str, forecast_meta: dict) -> dict:
    return {"engine_version": C.ENGINE_VERSION, "model": selected, "model_label": forecast_meta["model_label"],
            "turnout_model": forecast_meta["turnout_model"], "random_seed": C.RANDOM_SEED,
            "n_sims": forecast_meta["n_sims"], "data_fingerprint": data_fingerprint(),
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat()}
