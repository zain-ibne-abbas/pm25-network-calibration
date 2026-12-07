"""Build the 1-minute modelling dataset from the raw Tryner et al. (2020) files.

Steps
1. Parse the raw 3-second MegunoLink logs of test rigs 1 and 2
   (rig 1 = SPS30 sensors A-D, rig 2 = SPS30 sensors E-H).
2. Remove logging glitches (readings outside the valid range become missing).
3. Average to 1 minute (the paper also averaged to 1 minute) and convert local time to UTC.
4. Average the TEOM reference to the same 1-minute grid.
5. Keep only the minutes inside the Experiment 1 steady-state test windows of the chosen aerosols.

Output: one row per minute with columns
    time, aerosol, point, ref_pm25, SPS30_A ... SPS30_H
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from utils import load_config, p

TIMEPLOT = re.compile(r"\{TIMEPLOT[^}]*\}")
# Positions of the PM2.5 values of SPS30 sensors 1-4 inside a cleaned log line
# (see README of low_cost_sensors.zip: columns 5, 15, 25, 35, 1-based, after time/plot columns).
PM25_IDX = (4, 14, 24, 34)


def parse_rig_logs(log_dir: str, rig: int, lo: float, hi: float) -> tuple[pd.DataFrame, dict]:
    letters = "ABCD" if rig == 1 else "EFGH"
    cols = [f"SPS30_{c}" for c in letters]
    rows, n_lines, n_bad = [], 0, 0
    for f in sorted(glob.glob(os.path.join(log_dir, f"Log_test_rig_{rig}_*.txt"))):
        with open(f, errors="ignore") as fh:
            for line in fh:
                if "\t" not in line:
                    continue
                t, rest = line.split("\t", 1)
                vals = TIMEPLOT.sub("", rest).strip().split(",")
                if len(vals) <= max(PM25_IDX):
                    continue
                try:
                    ts = pd.Timestamp(t.strip().rstrip(":"))
                    pm = [float(vals[i]) for i in PM25_IDX]
                except ValueError:
                    continue
                n_lines += 1
                for k, v in enumerate(pm):
                    if not (lo <= v <= hi) or np.isnan(v):
                        pm[k] = np.nan
                        n_bad += 1
                rows.append([ts] + pm)
    df = pd.DataFrame(rows, columns=["time"] + cols).set_index("time").sort_index()
    df = df[~df.index.duplicated()]
    return df, {"rig": rig, "lines": n_lines, "glitch_values_removed": n_bad}


def main():
    cfg = load_config()
    d = cfg["data"]
    raw = p(d["raw_dir"])
    lo, hi = d["valid_range_ugm3"]

    frames, stats, glitch = [], [], []
    for rig in (1, 2):
        df, st = parse_rig_logs(str(raw / d["raw_logs_subdir"]), rig, lo, hi)
        frames.append(df.resample("1min").mean())
        glitch.append(df.isna().resample("1min").sum())
        stats.append(st)
    sens = frames[0].join(frames[1], how="outer")
    sens.index = sens.index + pd.Timedelta(hours=d["local_to_utc_hours"])
    gl = glitch[0].join(glitch[1], how="outer").fillna(0)
    gl.index = gl.index + pd.Timedelta(hours=d["local_to_utc_hours"])

    teom = pd.read_csv(raw / d["teom_file"], parse_dates=["datetime"])
    teom = teom.set_index("datetime")["tmoTEOMAMC_0"]
    teom.index = teom.index.tz_localize(None)
    teom = teom.resample("1min").mean()
    if d["clip_negative_reference"]:
        teom = teom.clip(lower=0)

    pts = pd.read_csv(raw / d["test_points_file"])
    pts = pts[pts.evaluation.isna() & pts.rh.isna() & pts.psl_size.isna() & pts.aerosol.isin(d["aerosols"])]
    pts = pts.drop_duplicates(["start", "end", "aerosol", "point"])

    out = []
    for _, r in pts.iterrows():
        a = pd.Timestamp(r.start).tz_localize(None)
        b = pd.Timestamp(r.end).tz_localize(None)
        w = sens.loc[a:b].copy()
        w["ref_pm25"] = teom.reindex(w.index)
        w["aerosol"], w["point"] = r.aerosol, int(r.point)
        w["teom_point_mean_published"] = r.teom
        out.append(w)
    data = pd.concat(out).reset_index().rename(columns={"index": "time"})
    data = data.dropna(subset=["ref_pm25"])                      # a target value is required
    data = data.dropna(subset=d["sensors"], how="all")           # minutes with no sensor at all are unusable
    cols = ["time", "aerosol", "point", "ref_pm25"] + d["sensors"] + ["teom_point_mean_published"]
    data = data[cols].sort_values("time").reset_index(drop=True)

    outp = p(d["processed_file"])
    outp.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(outp, index=False)

    # ---- summary printed and saved for the report ----
    summ = data.groupby("aerosol").agg(
        minutes=("ref_pm25", "size"), levels=("point", "nunique"),
        ref_min=("ref_pm25", "min"), ref_max=("ref_pm25", "max"), ref_mean=("ref_pm25", "mean"))
    miss = data.groupby("aerosol")[d["sensors"]].apply(lambda g: g.isna().sum().sum())
    summ["missing_sensor_values_1min"] = miss
    g_in = gl.reindex(pd.DatetimeIndex(data.time)).fillna(0)
    g_in["aerosol"] = data.aerosol.values
    summ["glitch_values_removed_3s"] = g_in.groupby("aerosol")[d["sensors"]].sum().sum(axis=1).astype(int)
    ratio = data.groupby("aerosol").apply(
        lambda g: (g[d["sensors"]].mean(axis=1) / g.ref_pm25).where(g.ref_pm25 > 5).median())
    summ["median_sensor_to_ref_ratio"] = ratio
    tdir = p(cfg["output"]["tables_dir"]); tdir.mkdir(parents=True, exist_ok=True)
    summ.round(3).to_csv(tdir / "dataset_summary.csv")
    pd.DataFrame(stats).to_csv(tdir / "raw_parsing_stats.csv", index=False)

    # validation against the authors' published per-point averages (sensor A and the TEOM)
    pub = pd.read_csv(raw / d["test_points_file"])
    pub = pub[(pub.sensor == "Sensirion") & (pub.size_fraction == "PM2.5") & pub.evaluation.isna()
              & pub.rh.isna() & pub.psl_size.isna() & pub.aerosol.isin(d["aerosols"])]
    ours = data.groupby(["aerosol", "point"])[d["sensors"] + ["ref_pm25"]].mean()
    val = []
    for (aer, pt), g in pub.groupby(["aerosol", "point"]):
        for _, r in g.iterrows():
            val.append(dict(aerosol=aer, point=pt, unit=r.unit, published=r.ug_m3,
                            ours=ours.loc[(aer, pt), f"SPS30_{r.unit}"]))
    val = pd.DataFrame(val)
    val["abs_diff"] = (val.ours - val.published).abs()
    val.to_csv(tdir / "parsing_validation.csv", index=False)

    print(pd.DataFrame(stats))
    print(summ.round(2))
    print(f"Parsing check vs authors' averages: median |diff| = {val.abs_diff.median():.3f} ug/m3, "
          f"max = {val.abs_diff.max():.3f}, corr = {val[['ours','published']].corr().iloc[0,1]:.5f}")
    print(f"Saved {len(data)} rows to {outp}")


if __name__ == "__main__":
    main()
