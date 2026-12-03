# Stage 1 calibration

Each seed uses ten predetermined environment slots. For each slot, an A arm receives a six-window heating pulse and a B arm remains under default thermostat control. Both arms use identical FMU initialization and three-day warmup, 5-second observations, and two deterministic repeats for each window/dose cell.

For each 5-second response interval, the response is the A/B indoor-temperature increment difference. The seven design columns are the 5-second left-endpoint Euler sum, here one term: `5 * [Q_left, X1_left, ..., X6_left]`. The six lag columns use the causal historical Q-window means defined in the configuration. Each environment is fit by no-intercept rank-seven SVD OLS; environment estimates are averaged equally to form the calibration candidate. The candidate is retained for post-fit evaluation only and remains marked `awaiting_review`.

The compact per-seed reference files are in `configs/seed*/reference.json`. Raw A/B trajectories and checkpoints are excluded from Git. `prepare_suite.py` validates the FMU and creates an external workspace for fresh collection.
