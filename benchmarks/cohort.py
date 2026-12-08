"""Read assay tables and fit feature scales on training participants."""
import csv
import gzip

import numpy as np
import pandas as pd


def read_table(folder, name):
    files = [p for p in (folder / (name + ".csv"), folder / (name + ".csv.gz")) if p.is_file()]
    if len(files) != 1:
        raise ValueError(f"Expected exactly one {name} CSV or compressed CSV")
    path = files[0]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    id_columns = [field for field in ("eid", "sample_id") if field in header]
    if len(id_columns) != 1 or len(set(header)) != len(header):
        raise ValueError(f"Expected one identifier column and unique headers in {path.name}")
    identifier = id_columns[0]
    missing = {key: ["", "NA", "N/A", "NaN", "nan"] for key in header if key != identifier}
    frame = pd.read_csv(path, dtype={identifier: str}, keep_default_na=False, na_values=missing)
    frame.rename(columns={identifier: "sample_id"}, inplace=True)
    frame["sample_id"] = frame["sample_id"].str.strip()
    if frame["sample_id"].eq("").any() or frame["sample_id"].duplicated().any():
        raise ValueError(f"Empty or repeated sample_id in {path.name}")
    return frame.set_index("sample_id")


def normalized_assay(frame, participants, is_metabolite):
    if len(frame.index.difference(participants.index)):
        raise ValueError("Assay table contains a sample_id absent from participants")
    raw = frame.reindex(participants.index).to_numpy(dtype=float)
    if np.isinf(raw).any():
        raise ValueError("Assay values must be finite or missing")
    observed = np.isfinite(raw)
    if is_metabolite:
        observed &= raw >= 0
        raw = np.log1p(np.where(observed, raw, 0.0))
    train_observed = observed & participants["split"].eq("train").to_numpy()[:, None]
    count = train_observed.sum(axis=0)
    if np.any(count == 0):
        raise ValueError("Each feature needs at least one observed training measurement")
    mean = np.where(train_observed, raw, 0.0).sum(axis=0) / count
    centered = np.where(observed, raw - mean, 0.0)
    sd = np.sqrt(np.where(train_observed, centered**2, 0.0).sum(axis=0) / count)
    return centered / np.where(sd > 0, sd, 1.0), observed
