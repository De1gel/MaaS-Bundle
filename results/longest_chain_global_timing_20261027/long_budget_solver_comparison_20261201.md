# Long-budget regional B&B, CCP and SLSQP under four provision costs

The 56 problems are the 14 saved fixed-assignment endpoints of Sioux Falls
start 85 under each of the four cost functions in
nonlinear_cost_validation_20261201.md. The assignment, choice constraints
and route valuation are the same across cost cases.

B&B used a per-region cap of 300 seconds and target absolute profit gap
0.001. It used root choice separation, budget polytope envelopes and node
bound tightening. Previous bounds from the same cost objective and checked
menus were retained. The wall time for root separation counts in this
budget. B&B may finish early when its gap closes. Four additional runs used a
600-second cap for linear region 1, convex region 1 and concave regions 1
and 3. All 14 nonconvex regions also received a 180-second pass. The latter
added the same-region linear profit upper bound as a valid LP row.

CCP and SLSQP use the same archived starting menu and initial choice rows
for each pair of runs. They test the saved NLP entry for full feasibility
and use the saved endpoint if the entry fails. Both add omitted violated
choice rows by ordered bundle pair and restart from a full-region feasible
menu. CCP has a 90-second limit and a 200-step limit per restricted solve.
SLSQP uses up to 2,000 iterations per restricted solve with recovery
disabled. Both have a 30-round constraint-generation limit. All timings
were measured while processes shared the machine.

For nonlinear CCP, convex costs use an epigraph with supporting cuts.
Concave costs use an affine tangent majorant. The nonconvex example uses
the quadratic majorant with Hessian upper bound
$\boldsymbol k\boldsymbol k^\top/36$ per subscriber. Reported profits
always use the actual provision cost.

## Summary

$L$ is the largest fully feasible profit found by any of the three
methods. $U$ is the smallest available upper bound for that fixed
assignment. The convex and nonconvex benchmark costs are pointwise at
least their linear baseline, so for them the linear-case upper bound
also applies. In particular, $P_{\mathrm{nonconvex}}\le P_{\mathrm{linear}}$
for every feasible menu. All reported menus were checked against every
original choice constraint to tolerance 1e-7.

| Cost | Prior B&B gaps ≤ 0.001 | Final gaps ≤ 0.001 | Final median U − L | Final worst U − L | CCP gaps ≤ 0.001 | SLSQP gaps ≤ 0.001 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| linear | 13/14 | 13/14 | 9.75923e-05 | 0.00611418 | 13/14 | 13/14 |
| convex | 7/14 | 11/14 | 0.000983136 | 0.0413079 | 11/14 | 11/14 |
| concave | 4/14 | 10/14 | 0.000990874 | 0.0220486 | 10/14 | 8/14 |
| nonconvex | 0/14 | 0/14 | 0.110405 | 0.119923 | 0/14 | 0/14 |

A local solver's true regional profit loss is between
$L-P_{\mathrm{solver}}$ and $U-P_{\mathrm{solver}}$. The following table
reports the latter quantity.

| Cost | CCP median loss bound | CCP worst loss bound | SLSQP median loss bound | SLSQP worst loss bound | CCP median seconds | SLSQP median seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| linear | 9.75941e-05 | 0.0391997 | 9.75983e-05 | 0.00611418 | 1.670 | 1.056 |
| convex | 0.000983139 | 0.0413079 | 0.000983137 | 0.0413079 | 2.593 | 1.081 |
| concave | 0.000990883 | 0.0516973 | 0.000998482 | 0.0220486 | 2.296 | 1.554 |
| nonconvex | 0.110405 | 0.119923 | 0.110405 | 0.119923 | 1.847 | 1.070 |

## Regional profit and loss bounds

### Linear cost

| Region | Best feasible L | Upper U | U − L | CCP profit | U − CCP | SLSQP profit | U − SLSQP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14.29915127 | 14.30526546 | 0.00611418 | 14.26606575 | 0.03919970 | 14.29915127 | 0.00611419 |
| 2 | 14.66355851 | 14.66363580 | 0.00007728 | 14.66355848 | 0.00007731 | 14.66355851 | 0.00007728 |
| 3 | 14.75266547 | 14.75275985 | 0.00009437 | 14.75266548 | 0.00009437 | 14.75266525 | 0.00009460 |
| 4 | 14.76938633 | 14.76947968 | 0.00009334 | 14.76938633 | 0.00009334 | 14.76938633 | 0.00009334 |
| 5 | 14.83241697 | 14.83251201 | 0.00009504 | 14.83241697 | 0.00009504 | 14.83241697 | 0.00009504 |
| 6 | 14.95037705 | 14.95047684 | 0.00009979 | 14.95037704 | 0.00009981 | 14.95037706 | 0.00009979 |
| 7 | 15.01330559 | 15.01340438 | 0.00009879 | 15.01330559 | 0.00009879 | 15.01330558 | 0.00009880 |
| 8 | 15.06303794 | 15.06312293 | 0.00008499 | 15.06303794 | 0.00008499 | 15.06303794 | 0.00008499 |
| 9 | 15.09933233 | 15.09942788 | 0.00009554 | 15.09933233 | 0.00009554 | 15.09933233 | 0.00009555 |
| 10 | 15.13849511 | 15.13859153 | 0.00009641 | 15.13849512 | 0.00009641 | 15.13849512 | 0.00009641 |
| 11 | 15.18725056 | 15.18735028 | 0.00009971 | 15.18725057 | 0.00009971 | 15.18725056 | 0.00009971 |
| 12 | 15.23946845 | 15.24042461 | 0.00095615 | 15.23946846 | 0.00095615 | 15.23946846 | 0.00095615 |
| 13 | 15.28649498 | 15.28741602 | 0.00092104 | 15.28649499 | 0.00092104 | 15.28649463 | 0.00092140 |
| 14 | 15.32338055 | 15.32435516 | 0.00097461 | 15.32338055 | 0.00097461 | 15.32338050 | 0.00097466 |

### Convex cost

| Region | Best feasible L | Upper U | U − L | CCP profit | U − CCP | SLSQP profit | U − SLSQP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.65255847 | 13.69386634 | 0.04130786 | 13.65255847 | 0.04130787 | 13.65255848 | 0.04130786 |
| 2 | 14.05399807 | 14.05496661 | 0.00096854 | 14.05399808 | 0.00096854 | 14.05399808 | 0.00096854 |
| 3 | 14.14144585 | 14.14241291 | 0.00096706 | 14.14144585 | 0.00096707 | 14.14144585 | 0.00096706 |
| 4 | 14.15923780 | 14.16023649 | 0.00099868 | 14.15923780 | 0.00099869 | 14.15923781 | 0.00099868 |
| 5 | 14.21954982 | 14.22044474 | 0.00089491 | 14.21954982 | 0.00089491 | 14.21954982 | 0.00089491 |
| 6 | 14.38743451 | 14.39469336 | 0.00725885 | 14.38743447 | 0.00725890 | 14.38743451 | 0.00725885 |
| 7 | 14.44613434 | 14.44713209 | 0.00099774 | 14.44613434 | 0.00099775 | 14.44613434 | 0.00099774 |
| 8 | 14.49064724 | 14.49164615 | 0.00099891 | 14.49064721 | 0.00099894 | 14.49064724 | 0.00099891 |
| 9 | 14.54475074 | 14.54570667 | 0.00095593 | 14.54475074 | 0.00095593 | 14.54475074 | 0.00095593 |
| 10 | 14.59122120 | 14.59392217 | 0.00270097 | 14.59122121 | 0.00270097 | 14.59122121 | 0.00270097 |
| 11 | 14.63420245 | 14.63520085 | 0.00099840 | 14.63420245 | 0.00099840 | 14.63420245 | 0.00099840 |
| 12 | 14.68989312 | 14.69085209 | 0.00095897 | 14.68989312 | 0.00095897 | 14.68989312 | 0.00095897 |
| 13 | 14.73633970 | 14.73726340 | 0.00092369 | 14.73633970 | 0.00092369 | 14.73633970 | 0.00092369 |
| 14 | 14.77605241 | 14.77692582 | 0.00087340 | 14.77605242 | 0.00087340 | 14.77605241 | 0.00087340 |

### Concave cost

| Region | Best feasible L | Upper U | U − L | CCP profit | U − CCP | SLSQP profit | U − SLSQP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14.97081179 | 14.99028905 | 0.01947725 | 14.93859173 | 0.05169732 | 14.97081180 | 0.01947725 |
| 2 | 15.29787779 | 15.31992640 | 0.02204861 | 15.29787779 | 0.02204861 | 15.29787779 | 0.02204861 |
| 3 | 15.37711432 | 15.37810489 | 0.00099056 | 15.37711431 | 0.00099058 | 15.37710236 | 0.00100254 |
| 4 | 15.39329742 | 15.39690080 | 0.00360337 | 15.39329741 | 0.00360339 | 15.39329743 | 0.00360337 |
| 5 | 15.45405880 | 15.45505757 | 0.00099876 | 15.45405880 | 0.00099876 | 15.45405880 | 0.00099877 |
| 6 | 15.54124512 | 15.55907609 | 0.01783096 | 15.54124511 | 0.01783098 | 15.54124513 | 0.01783096 |
| 7 | 15.60272462 | 15.60371429 | 0.00098967 | 15.60272462 | 0.00098967 | 15.60272462 | 0.00098967 |
| 8 | 15.65216928 | 15.65313628 | 0.00096700 | 15.65216928 | 0.00096700 | 15.65216928 | 0.00096700 |
| 9 | 15.67440614 | 15.67539098 | 0.00098484 | 15.67440615 | 0.00098484 | 15.67440615 | 0.00098484 |
| 10 | 15.70916374 | 15.71015494 | 0.00099120 | 15.70916374 | 0.00099120 | 15.69832692 | 0.01182803 |
| 11 | 15.75283195 | 15.75383016 | 0.00099821 | 15.75283196 | 0.00099821 | 15.75283196 | 0.00099821 |
| 12 | 15.80499189 | 15.80594957 | 0.00095767 | 15.80499189 | 0.00095767 | 15.80499189 | 0.00095768 |
| 13 | 15.85239902 | 15.85336292 | 0.00096389 | 15.85239903 | 0.00096389 | 15.85239903 | 0.00096389 |
| 14 | 15.88787633 | 15.88885401 | 0.00097768 | 15.88787633 | 0.00097768 | 15.88787633 | 0.00097768 |

### Nonconvex cost

| Region | Best feasible L | Upper U | U − L | CCP profit | U − CCP | SLSQP profit | U − SLSQP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14.18941140 | 14.30526546 | 0.11585405 | 14.18941140 | 0.11585405 | 14.18772714 | 0.11753832 |
| 2 | 14.55401322 | 14.66363580 | 0.10962257 | 14.55401319 | 0.10962261 | 14.55401323 | 0.10962257 |
| 3 | 14.64457608 | 14.75275985 | 0.10818377 | 14.64457608 | 0.10818377 | 14.64457608 | 0.10818377 |
| 4 | 14.66080602 | 14.76947968 | 0.10867365 | 14.66080603 | 0.10867365 | 14.66080603 | 0.10867365 |
| 5 | 14.72456431 | 14.83251201 | 0.10794769 | 14.72456431 | 0.10794769 | 14.72453805 | 0.10797396 |
| 6 | 14.83055357 | 14.95047684 | 0.11992327 | 14.83055352 | 0.11992332 | 14.83055358 | 0.11992327 |
| 7 | 14.90122556 | 15.01340438 | 0.11217882 | 14.90122556 | 0.11217882 | 14.90122551 | 0.11217887 |
| 8 | 14.95198747 | 15.06312293 | 0.11113546 | 14.95198748 | 0.11113546 | 14.95198747 | 0.11113546 |
| 9 | 14.98623171 | 15.09942788 | 0.11319616 | 14.98623172 | 0.11319616 | 14.98623171 | 0.11319616 |
| 10 | 15.02349072 | 15.13859153 | 0.11510080 | 15.02349072 | 0.11510081 | 15.02349073 | 0.11510080 |
| 11 | 15.07792892 | 15.18735028 | 0.10942135 | 15.07792892 | 0.10942135 | 15.07792893 | 0.10942135 |
| 12 | 15.12972427 | 15.24042461 | 0.11070034 | 15.12972427 | 0.11070034 | 15.12972427 | 0.11070034 |
| 13 | 15.17737020 | 15.28741602 | 0.11004582 | 15.17737020 | 0.11004582 | 15.17737012 | 0.11004590 |
| 14 | 15.21424636 | 15.32435516 | 0.11010879 | 15.21424637 | 0.11010879 | 15.21424636 | 0.11010880 |

## Reproduction

For each value of --cost-case in linear, convex, concave and nonconvex:

    PYTHONPATH=src python scripts/compare-regional-cost-solvers.py \
      --cost-case convex --ccp-seconds 90 \
      --calls 4 7 10 14 17 20 23 25 27 28 32 34 38 41 \
      --output /tmp/maas-local-convex.json

    PYTHONPATH=src python scripts/refine-regional-global-bounds.py \
      --cost-case convex --seconds 300 --gap 0.001 \
      --node-tightening --budget-polytope --separate-root \
      --previous /tmp/maas-convex-prior/bounds.json \
      --calls 4 7 10 14 17 20 23 25 27 28 32 34 38 41 \
      --output /tmp/maas-bnb-convex

For the additional nonconvex pass, also use --linear-reference with the
same region's linear bound report and --seconds 180.

The prior file contains the best previously recorded same-objective full
feasible menus and corresponding valid upper bounds. The runner can start
fresh by omitting --previous.
