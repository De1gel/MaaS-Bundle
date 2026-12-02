# Regional upper-bound relaxation experiment, 2026-12-01

The experiment uses the 14 completed fixed-assignment regions of the saved
Sioux Falls start-85 trajectory. The comparison quantity is the numerical
upper bound on fixed-region profit minus the profit of the original,
full-region feasible SLSQP menu. Final lower-bound menus were checked against
all choice constraints at tolerance `1e-7`. The LP bounds use dual-residual
correction and floating-point padding.

## Best measured bounds

The new bounds put 13/14 original SLSQP returns within 0.0001 of their
regional optima, and 14/14 within 0.01. The November 30 record had 3/14
and 6/14 at those tolerances. Region 1 is the only region above 0.001.
The table uses the smallest available numerical upper bound for each region.

| Region | Final NLP | Previous SLSQP loss bound | Best upper bound | New SLSQP loss bound | Method |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 4 | 0.3870499999 | 14.3052724903 | 0.0061212198 | Root choice separation with both tightenings |
| 2 | 7 | 0.1926125141 | 14.6636357911 | 0.0000772774 | Root choice separation and node tightening |
| 3 | 10 | 0.1142158735 | 14.7527598444 | 0.0000945942 | Node tightening and budget polytope |
| 4 | 14 | 0.0832160663 | 14.7694796723 | 0.0000942346 | Node tightening and budget polytope |
| 5 | 17 | 0.0150992119 | 14.8325120015 | 0.0000950320 | Node tightening and budget polytope |
| 6 | 20 | 0.0586061270 | 14.9504768390 | 0.0000997836 | Node tightening and budget polytope |
| 7 | 23 | 0.0057878917 | 15.0134043771 | 0.0000987928 | Node tightening and budget polytope |
| 8 | 25 | 0.0082393227 | 15.0631229290 | 0.0000849872 | Node tightening and budget polytope |
| 9 | 27 | 0.0082093408 | 15.0994278725 | 0.0000955402 | Node tightening and budget polytope |
| 10 | 28 | 0.0233737816 | 15.1385915219 | 0.0000966458 | Node tightening and budget polytope |
| 11 | 32 | 0.0158172978 | 15.1873502705 | 0.0000997057 | Node tightening and budget polytope |
| 12 | 34 | 0.0000995125 | 15.2395678316 | 0.0000995126 | November 30 record |
| 13 | 38 | 0.0000102195 | 15.2865048471 | 0.0000102196 | November 30 record |
| 14 | 41 | 0.0000127389 | 15.3233932429 | 0.0000127390 | November 30 record |

## Relaxations tested

- **Node tightening.** Intersect the existing LP relaxation with
  $P\ge L-10^{-7}$ for incumbent $L$. Bound two coordinates in the selected
  bundle by solving up to four auxiliary LPs. If a coordinate range shrinks
  by more than 20%, rebuild the support cuts and upper envelope on the
  smaller box. Every point that could improve the incumbent satisfies the
  cutoff and lies inside the recomputed bounds. A variant applies this only
  when the node's upper gap is at most 0.2.
- **Bundle budget polytope.** For demand $D_b$ and linear cost vector
  $q_b=D_bk$, the objective is $P=\sum_b(D_bC_b-q_b^\top\varepsilon_b)$.
  Any improving point satisfies

  $$
  q_b^\top\varepsilon_b
  \le \sum_a D_a\bar C_a-L-\sum_{a\ne b}q_a^\top\ell_a .
  $$

  Here $\bar C_a$ bounds the price and $\ell_a$ is the lower allowance
  corner of the node. The root LP with the profit cutoff supplies a second
  upper bound on $q_b^\top\varepsilon_b$. Use the smaller bound, with
  numerical padding. Intersect the allowance box with this halfspace and
  apply Jensen's inequality to the resulting vertices, including box-edge
  intersections. This uses the linear provision cost and the per-bundle
  dependence of valuations.
- **Root choice separation.** At the root LP maximizer, scan the original
  selection constraints. For each ordered pair, add up to three omitted rows
  that remain violated after LP relaxation at the current corner weights.
  Rebuild the root for the expanded row set. Up to three passes are used,
  within a 22-second allowance charged to the total search budget.

Four 120-second process runs per method provide an initial comparison.
These are the gaps $U-L$ against the best full-region feasible menu of each
run. Processes shared the machine. Process-level runs and the older
thread-batched runs have different throughputs.

| Region | Box LP | Node tightening | Node tightening and budget polytope |
| ---: | ---: | ---: | ---: |
| 1 | 0.149375 | 0.281821 | 0.297270 |
| 2 | 0.060315 | 0.036875 | 0.049525 |
| 3 | 0.018173 | 0.000981 | 0.000947 |
| 4 | 0.005259 | 0.000997 | 0.000911 |

The thread-batched screening also compared support-cut densification,
initial root choice separation, the budget polytope alone and a Lagrangian
upper bound. Densifying the supports reduced the root LP upper bounds and
processed fewer nodes, giving weaker 120-second search bounds on these four
cases. The budget polytope alone helped regions 2 and 4. Separate
five-dimensional Lagrangian searches with fixed LP multipliers and nine
seconds of additional budget gave no root bound improvement on these four
cases. In the 210-second runs, combining choice separation and node
tightening performed best on regions 1 and 2. These runs added 17 original
rows for region 1 and 19 for region 2.

## Reproduction

The implementation is in scripts/refine-regional-global-bounds.py. The
following commands use the saved trace and cached route-oracle data. Run in
the MaaS Bundle environment.

    PYTHONPATH=src python scripts/refine-regional-global-bounds.py \
      --separate-root --node-tightening --budget-polytope --calls 4 \
      --seconds 300 --gap 0.0005 --output /tmp/maas-regional-call-4

    PYTHONPATH=src python scripts/refine-regional-global-bounds.py \
      --separate-root --node-tightening --calls 7 \
      --seconds 300 --gap 0.00008 --output /tmp/maas-regional-call-7

    PYTHONPATH=src python scripts/refine-regional-global-bounds.py \
      --node-tightening --budget-polytope --calls 14 \
      --seconds 120 --gap 0.0001 --output /tmp/maas-regional-call-14

Apply the last configuration separately to calls 10, 17, 20, 23, 25, 27, 28
and 32 with a 210-second budget for the other endpoints 3–11.
The gated variant adds --node-gap-limit 0.2. Search throughput depends on
the number of concurrent experiments and solver versions.

The bounds were checked against two quadratic instances with known optimum
0.64, with and without the strengthening options. A vertex regression test
checks the edge intersections on a box with a fixed coordinate.
