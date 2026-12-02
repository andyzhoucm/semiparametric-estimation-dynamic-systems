# old_HAVC

Archived BESTEST Air comparison using the already executed seven-day linear HVAC experiment. This directory records final metrics only; raw FMU trajectories and checkpoints remain on the experiment machine.

| Seed | 2018 one-step DML | Existing iterative DML | Neural ODE trajectory MSE |
|---|---:|---:|---:|
| 20261130 | 59.38% | 8.37% | 76.24% |
| 20261201 | 56.11% | 15.77% | 76.84% |
| 20261202 | 9.64% | 10.49% | 91.80% |
| Mean ± sample SD | 41.71% ± 27.82 pp | 11.54% ± 3.81 pp | 81.63% ± 8.81 pp |

## Setting

Each seed has its own independently generated seven-day BESTEST Air natural-operation dataset. Only active heating intervals are used for Stage 2. The structural model is linear in seven integrated treatment coefficients: instantaneous heat input plus six historical heat-input windows. The observation grid is 5 seconds and the identification interval is 30 seconds. The established iterative DML uses cross-fitted nuisance functions, an orthogonal score, and Newton updates; its nuisance gradient function is trained once because the structural gradient is theta-independent. The 2018 comparator is a single partially-linear/DML solve with one cross-fitted outcome nuisance and one cross-fitted treatment nuisance, followed by one linear solve and no iteration. Neural ODE is direct joint trajectory MSE identification with a 128-128 background network, 5 second integration, and the reported early-stopped/best checkpoint.

The reported percentage is relative L2 parameter error against that seed's Stage 1 reference estimate. Stage 1 references are seed-specific; they are not pooled across seeds. The table is an archival result record, not a new rerun.

`code/` contains the DML/ODE implementation and shared original HVAC nuisance model/run/data helpers used by the archived comparison. No raw data or model checkpoints are included.
