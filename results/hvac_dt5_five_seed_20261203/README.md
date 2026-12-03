# Final HVAC five-seed results

See `FIVE_SEED_THREE_METHOD_REPORT.md` for the complete comparison.

| Method | Mean relative parameter error | Sample SD |
|---|---:|---:|
| Iterative DML | 9.98% | 7.11 pp |
| Single-step DML | 51.10% | 21.57 pp |
| Neural ODE MSE | 74.47% | 4.57 pp |

Errors are relative to matching Stage 1 5-second left-Euler calibration candidates. The candidates remain marked `awaiting_review`; they are not physical truth. No raw trajectories or model checkpoints are stored here.
