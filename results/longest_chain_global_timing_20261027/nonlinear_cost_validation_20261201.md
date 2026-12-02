# Nonlinear provision costs on the Sioux Falls start-85 trajectory

The benchmark reuses all 14 completed fixed-assignment regions from start 85.
It keeps the traveler assignments, trip-frequency distributions and choice
oracle fixed. The nonlinear runs re-solve each regional NLP by SLSQP with
constraint generation under the corresponding cost. The branch-and-bound
runner starts from feasible menus scored under that same cost.

Let $s_b=\boldsymbol k^\top\boldsymbol\varepsilon_b$ be the baseline linear
cost per subscriber. The four costs used on both subscriptions are

| Case | Per-subscriber cost |
| --- | --- |
| Linear | $s_b$ |
| Convex | $s_b+0.25s_b^2/(s_b+10)$ |
| Concave | $s_b-0.25s_b^2/(s_b+10)$ |
| Nonconvex | $s_b+0.25(1-\cos(s_b/3))$ |

All four are coordinatewise nondecreasing. The nonconvex case uses an affine
minorant on each box, based on the second derivative bound $-1/36$ in $s_b$
and the separate valid plane $K_b\ge s_b$. The convex version uses affine
supports, and the concave version shares the valuation envelope weights with
the cost minorant.

## 65 seconds per region

The search budget excludes the SLSQP initialization and final feasibility
audit. Independent processes shared the machine. Each upper bound below
comes from its own search, with no legacy upper bounds applied. These are
floating-point numerical bounds for the fixed-assignment regions. Each final
menu was checked against every original choice inequality, with tolerance
1e-7.

| Cost | Gap at most 0.001 | Gap at most 0.01 | Median gap | Worst gap | Feasible new SLSQP |
| --- | ---: | ---: | ---: | ---: | --- |
| linear | 10/14 | 11/14 | 0.000981538 | 0.427851 | Archived seed |
| convex | 5/14 | 7/14 | 0.0105412 | 0.665444 | 14/14 |
| concave | 4/14 | 7/14 | 0.0120939 | 0.534491 | 13/14 |
| nonconvex | 0/14 | 0/14 | 0.29183 | 2.34382 | 13/14 |

The largest full-region violation of the reported lower-bound menus was
1.2e-10. On the seven regions with matched floor-only and affine runs
for the nonconvex cost, the median gap fell from 6.80622 to 2.0107.

## Profit intervals by region

Each cell shows the lower and upper bound, rounded outward.

| Region | Saved NLP | Linear | Convex | Concave | Nonconvex |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 14.299151–14.727003 | 13.652558–14.202905 | 14.970811–15.505304 | 14.189411–14.837701 |
| 2 | 7 | 14.663558–14.808356 | 14.053998–14.128647 | 15.297877–15.415487 | 14.554013–16.897834 |
| 3 | 10 | 14.752665–14.818931 | 14.141445–14.806890 | 15.377114–15.530628 | 14.644576–15.089853 |
| 4 | 14 | 14.769386–14.770298 | 14.159237–14.210447 | 15.386056–15.470146 | 14.659484–15.003058 |
| 5 | 17 | 14.832416–14.833389 | 14.219549–14.227373 | 15.454058–15.519493 | 14.724564–16.865371 |
| 6 | 20 | 14.950377–14.953314 | 14.387434–14.412555 | 15.541245–15.609383 | 14.830553–16.957539 |
| 7 | 23 | 15.013305–15.014298 | 14.446134–14.447134 | 15.602724–15.620854 | 14.901225–16.911925 |
| 8 | 25 | 15.063037–15.063975 | 14.490647–14.492295 | 15.652169–15.658228 | 14.951987–15.167475 |
| 9 | 27 | 15.099332–15.100293 | 14.544750–14.545741 | 15.674406–15.675391 | 14.986231–15.226320 |
| 10 | 28 | 15.138495–15.139494 | 14.579605–14.606698 | 15.709163–15.710218 | 15.023490–15.178556 |
| 11 | 32 | 15.187250–15.188240 | 14.634202–14.635201 | 15.752831–15.755613 | 15.077928–15.248210 |
| 12 | 34 | 15.239468–15.240425 | 14.687206–14.700466 | 15.804991–15.805950 | 15.129724–15.307088 |
| 13 | 38 | 15.286494–15.287451 | 14.736339–14.737264 | 15.852399–15.853363 | 15.175755–15.290319 |
| 14 | 41 | 15.323380–15.324356 | 14.776052–14.776926 | 15.887876–15.888855 | 15.214246–15.331333 |

## Selected 150-second refinements

These runs add root choice separation and retain the best bounds already
available for the same cost objective.

| Cost | Region | 65-second gap | Refined gap | Refined interval |
| --- | ---: | ---: | ---: | --- |
| convex | 1 | 0.550346 | 0.485438 | 13.652558–14.137997 |
| convex | 2 | 0.0746489 | 0.0324103 | 14.053998–14.086409 |
| convex | 3 | 0.665444 | 0.000967065 | 14.141445–14.142413 |
| convex | 12 | 0.0132593 | 0.000987861 | 14.689893–14.690881 |
| concave | 1 | 0.534491 | 0.33392 | 14.970811–15.304732 |
| concave | 2 | 0.117608 | 0.089488 | 15.297877–15.387366 |
| concave | 3 | 0.153513 | 0.0585715 | 15.377114–15.435686 |
| nonconvex | 1 | 0.648289 | 0.643072 | 14.189411–14.832484 |
| nonconvex | 2 | 2.34382 | 0.330402 | 14.554013–14.884415 |
| nonconvex | 6 | 2.12699 | 0.299814 | 14.830553–15.130368 |

The refinements brought the convex case to seven of 14 gaps at most
0.001. In region 12, the first convex-cost SLSQP run returned 14.68193550.
The 65-second B&B found a full-region feasible menu worth 14.68720652.
The 150-second refinement restarted SLSQP from that menu and obtained
14.68989306. Its numerical B&B upper bound is 14.69088092.

## Reproduction

Run in the MaaS Bundle environment. Each process can be launched separately
for throughput. This example runs all saved regional endpoints with convex
costs. The other cases use the corresponding value of --cost-case.

    PYTHONPATH=src python scripts/refine-regional-global-bounds.py \
      --cost-case convex --seconds 65 --gap 0.001 \
      --node-tightening --budget-polytope \
      --calls 4 7 10 14 17 20 23 25 27 28 32 34 38 41 \
      --output /tmp/maas-convex-cost

The longer refinements add --separate-root, use --seconds 150, and pass
--previous pointing to the corresponding 65-second report for that cost.

