# Agent instructions

Keep raw trajectories, `trajectories.npz`, fold split archives, per-round JSON, model checkpoints, and per-replication intermediate files out of Git. They are large and may contain sensitive generated data. Commit compact summaries, figures, configuration, and reports.

The active experiment is scalar nonlinear `Y`, scalar `D`, and exactly two relevant `Z` inputs. Preserve independent trajectories per fold, the `h/10` simulator step, seed schedule, nonlinear cubic/exponential drift, and left-endpoint integral convention used by the archived run. Do not reintroduce irrelevant padded Z coordinates into nuisance inputs.

Report parameter errors as percentages relative to theta0=2. Do not select models using the true parameter. Preserve the cross-fold epoch-selection protocol documented in the reports and label its theoretical limitations.

On a new machine, clone the repository, create a virtual environment, install `requirements.txt`, and run smoke tests before any Monte Carlo run. Never overwrite archived summaries without a new dated output directory.
