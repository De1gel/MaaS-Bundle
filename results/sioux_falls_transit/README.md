# Sioux Falls with line-based bus and metro, car, bike and walk (2026-12-02)

Instance: `src/maas_bundle/examples/sioux_falls_transit.py`. Road network and the full
OD table (528 pairs) are the TNTP data. The ten transit lines come from the `siouxfalls`
case of Open-TNM as distributed in `De1gel/Joint_bundle_path_user_equilibrium`
(`shape.txt`, `transit.txt`). Lines 1–6 are treated as metro and 7–10 as bus; the source
labels all ten as buses. Bundles hold bus, metro and car allowances; bike and walk are
outside the bundles. Fares, costs, values of time and trip frequencies are synthetic.

## Commands

```sh
python -c "from maas_bundle.examples.sioux_falls_transit import preprocess_transit_oracles as f; print(f())"
python -u scripts/run-sioux-falls-multistart.py --instance transit --starts 100 --workers 4 \
  --seed 20261019 --wall-seconds 300 --max-regions 100 --search-restarts 0 \
  --regional-solver ccp --oracle-cache results/sioux_falls_transit/dual_vertices.npz \
  --output-dir results/sioux_falls_transit/multistart_100_ccp_20261202
```

CCP stops when the profit improvement is at most 1e-4 times the profit and the menu
change is at most 1e-3 times the largest menu entry (both relative).

## Results (`multistart_100_ccp_20261202`)

- 96 of 100 starts return an assignment-consistent menu.
- Time per start (four processes in parallel): mean 9.8 s, median 7.0 s, 95% within 29.1 s, maximum 55.1 s.
- Profit over the 96 starts: mean 2.382, median 2.388, minimum 0.835, maximum 3.741 (start 94).
- Regions per start: mean 9.4, median 7, 95% within 27, maximum 41.
- Best menu: prices 10.02 and 19.09; allowances (bus, metro, car) 26.0, 22.4, 0.0 and
  62.4, 38.0, 4.1; 488, 328 and 240 traveler classes choose PAYG, basic and premium.

## Open problems

- Starts 73, 76 and 100 stop at the CCP iteration limit, and still do with 10,000
  iterations (`ccp_retries_20261202`). Each iteration uses about one LP solve and the run
  takes under 10 s, so this is not slow progress along a boundary; it has not been
  diagnosed. Start 11 stops at the cut-iteration limit in both runs.
- With the earlier absolute tolerances (1e-7 profit, 1e-6 step, 30-region limit) only 57
  starts completed. On those 57 starts the relative tolerances give a profit that is on
  average 0.075 (about 3%) lower; 25 agree within 0.001, 28 are lower by more than 0.01,
  2 are higher by more than 0.01, and the largest loss is 1.26. The best profit is 3.75
  under the strict tolerances and 3.74 under the relative ones. The strict batch was not
  kept in the repository.
- The manuscript (Section 6.3) and the extended abstract still report the five-mode
  instance in `results/sioux_falls_five_modes/`.
