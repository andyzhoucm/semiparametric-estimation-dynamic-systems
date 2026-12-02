# Semiparametric estimation for dynamic systems

This repository contains the paper and a collection of dynamic DML experiments. The current compact reference result is the nonlinear scalar-Y, scalar-D, two-relevant-Z experiment in `experiments/scalar_y_z2/` and `results/scalar_y_z2_R50/`. It is one experiment in the broader project, not the whole project.

The paper source is [`paper/article.tex`](paper/article.tex). Agent handoff instructions, completed experiments, results, open problems, and the experiment log are in [`AGENTS.md`](AGENTS.md).

Raw trajectories and intermediate per-replication artifacts remain outside Git. The repository stores final summaries, reports, figures, code, configuration, and provenance-level metadata.

Install dependencies with `pip install -r requirements.txt`. A new Monte Carlo run should write to a new output directory and must not overwrite the archived summaries.
