# 100-start five-mode Sioux Falls experiment, CCP regional solver

Same 100 initial menus as `multistart_100_20261019` (seeds 20261019–20261117), with every
restricted fixed-assignment problem solved by the feasible convex–concave procedure
(`maas_bundle.benchmarks.regional_ccp.CcpRegionalSolver`) instead of SLSQP.

```sh
python -u scripts/run-sioux-falls-multistart.py --starts 100 --workers 4 \
  --seed 20261019 --wall-seconds 300 --max-regions 30 --search-restarts 0 \
  --regional-solver ccp \
  --output-dir results/sioux_falls_five_modes/multistart_100_ccp_20261202
```

With the default limit of 400 CCP iterations per restricted problem, 97 starts return
assignment-consistent candidates. Starts 1, 78 and 81 stop with `outer_iteration_limit`
in one restricted problem whose profit is still increasing. They were rerun alone with
`--ccp-outer-iterations 10000 --ccp-cut-iterations 1000 --wall-seconds 3000`; the
results are in `../ccp_retries_20261202/` and all three complete.

`regional_workload_summary.json`, `regional_workload.csv` and the two figures were
produced by

```sh
python scripts/plot-sioux-falls-large-scale.py \
  --results-dir "$PWD/results/sioux_falls_five_modes/multistart_100_ccp_20261202" \
  --additional-results "$PWD/results/sioux_falls_five_modes/ccp_retries_20261202"
```

which also overwrites the manuscript copies of the figures. Runtime statistics add the
rerun time of the three starts to their first-pass time. Per-start times were measured
with four processes running concurrently.

The 14-region comparison against the branch-and-bound upper bounds is in
`../../longest_chain_global_timing_20261027/regional_solver_gap_20261202.json`.
