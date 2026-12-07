# Data

This project uses the public dataset of **Tryner et al. (2020)**, not the original (private) data of
Sousan et al. (2025). Raw files are NOT included in this submission because of their size (~170 MB).

## Download

1. Open https://doi.org/10.25675/10217/207239 (Mountain Scholar, Colorado State University).
2. Download these files:
   - `low_cost_sensors.zip` (129 MB) – raw 3-second logs of all low-cost sensors
   - `06_TEOM.csv` – 1-minute TEOM 1405 reference data
   - `01_sensor_mass_concentrations.csv` – start/end times and aerosol of each steady-state test point
3. Put them in `data/raw/` and unzip the archive there, so the folder looks like:

```
data/raw/
├── 01_sensor_mass_concentrations.csv
├── 06_TEOM.csv
└── low_cost_sensors/
    ├── README.txt
    ├── Log_test_rig_1_20190702.txt
    └── ... (33 log files)
```

The other files of the dataset (02–05, 07, 08, aging archives) are not used in Phase 1.

## Processed file

`python src/build_dataset.py` creates `data/processed/tryner_sps30_1min.csv` (1,665 rows):
one row per minute with `time, aerosol, point, ref_pm25, SPS30_A … SPS30_H`.

Citation: Tryner, J., Mehaffy, J., Miller-Lionberg, D., & Volckens, J. (2020). Dataset associated with
"Effects of aerosol type and simulated aging on performance of low-cost PM sensors". Colorado State University.
https://doi.org/10.25675/10217/207239
