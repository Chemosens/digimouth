# Example data

## `in_vitro_isoamyl_acetate_5min.csv`

Release of isoamyl acetate from an aqueous solution in a closed vial, measured by PTR-MS.
Used by `digimouth_optim_in_vitro_y0_dependency.py` to fit the in vitro convection model.

| Column | Content |
|---|---|
| `time` | time (s), from the start of the recording |
| `intensity` | PTR-MS signal of isoamyl acetate (m/z 131.107) |
| `file` | repetition: `expe_1`, `expe_2`, `expe_3` |

Experimental conditions, identical for the three repetitions (runs `CSDA177-test5min_1` to
`_3`, 7 April 2025):

| | |
|---|---|
| Sample | 2 mL of an aqueous solution of isoamyl acetate at 2 ppm, no agitation |
| Vial | 50 mL |
| Temperature | 22 °C |
| Equilibrium time before measurement | 5 min |
| Sweep gas flow (PTR-MS inlet) | 158 mL/min |
| PTR-MS acquisition | 500 ms per cycle |

The file is an extract (isoamyl acetate only) of the in vitro measurements of the Digimouth
project.

## `in_vitro_isoamyl_acetate_24april.zip`

Release of isoamyl acetate from an aqueous solution in a closed vial, measured by PTR-MS, twelve
runs recorded on 24 April 2025 (runs `CSDA185`). Used by `digimouth_optim_in_vitro_24april.ipynb`
and `digimouth_optim_in_vitro_24april_calibration.ipynb`.
The archive contains a single file, `data.csv`, which pandas reads directly:
`pd.read_csv("in_vitro_isoamyl_acetate_24april.zip")`.

| Column | Content |
|---|---|
| `time` | time (s), from the start of the recording |
| `intensity` | PTR-MS signal of isoamyl acetate (m/z 131.107), counts per 100 ms cycle |
| `file` | run, `expe01` to `expe12`, numbered in the order of the measurements during the day |
| `equilibrium_time` | equilibrium time before the measurement (min) |
| `replicate` | replicate number for this equilibrium time |

Experimental conditions, identical for the twelve runs:

| | |
|---|---|
| Sample | 2 mL of an aqueous solution of isoamyl acetate at 2 ppm, no agitation |
| Vial | 50 mL |
| Temperature | 22.4 °C |
| Equilibrium time before measurement | 5, 10, 15 or 20 min (3 replicates each) |
| Sweep gas flow (PTR-MS inlet) | 158 mL/min |
| PTR-MS acquisition | 100 ms per cycle |

Correspondence with the original run names:

| Run | Original name | Run | Original name |
|---|---|---|---|
| expe01 | CSDA185-test5minjour_1 | expe07 | CSDA185-test20minjour_2 |
| expe02 | CSDA185-test15minjour_1 | expe08 | CSDA185-test10minjour_2 |
| expe03 | CSDA185-test10minjour_1 | expe09 | CSDA185-test20minjour_3 |
| expe04 | CSDA185-test20minjour_1 | expe10 | CSDA185-test10minjour_3 |
| expe05 | CSDA185-test15minjour_2 | expe11 | CSDA185-test5minjour_3 |
| expe06 | CSDA185-test5minjour_2 | expe12 | CSDA185-test15minjour_3 |

Times are rounded to the millisecond and intensities to 0.01 count. The file is an extract
(isoamyl acetate only) of the in vitro measurements of the Digimouth project.
