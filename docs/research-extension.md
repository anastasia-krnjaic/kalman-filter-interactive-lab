# Study 2: controlled research extension

Singer's advantage in Study 1 raised two questions: does a more complex motion model still help after **parameter tuning**, and when does **soft gating** improve tracking? Tuning uses designated training routes; the selected settings are frozen before evaluation on different, held-out routes.

The tuned models have comparable held-out accuracy: their aggregate scores differ by approximately **5 mm**. The original Singer configuration still improves on original CV q=2 and q=6, but tuning narrows that advantage. With injected position spikes, gating usually helps; without injections its median effect is negligible, and individual runs can get worse in either condition. These are conditional synthetic results, not evidence that one method always wins.

Start with the [experimental design](#protocol-fixed-before-results), [parameter-tuning results](#calibration-and-sensitivity), [held-out model comparisons](#held-out-accuracy-and-paired-comparisons), [gating experiment](#what-does-soft-gating-contribute), or [reproduction instructions](#metrics-implementation-and-reproduction). The [Study 1 benchmark](methodology.md) remains unchanged.

The detailed tables and published CSVs retain their original terminology: **“calibration” / “calibrated” denote parameter tuning**. Here **uncertainty calibration** means agreement between reported uncertainty regions and observed coverage. The protocol, file names, identifiers, and numerical results are preserved.

## Protocol fixed before results

The [machine-readable protocol](../research/protocol.json) declares all nine trajectories, schedules, seeds, candidates, objectives, metrics, aggregation, examples, and expected run counts. Its SHA-256 was sealed before calibration; the selected parameters were frozen before held-out filtering. No grid expansion or protocol change followed inspection of results.

- Protocol SHA-256: `6f3611a4ce2922a7b212f07f7fd4c7880bc9a170551c954716b11732820e9874`.
- Baseline commit: `8eb48fdf1f4f39ad94d5117d2febc4aff5cba2a5`.
- Validated notebook SHA-256: `d7bff172b1b4d40c696ef13e4a83ae70ef260871b27ca9a1d96fdfcac01a7591`.
- Calibration: one variant per motion family, seeds **200–209**, continuous positions and the 20 s position outage.
- Held-out evaluation: two different variants per family, seeds **300–319**, all three position-availability conditions. These are six fixed paths with repeated sensor realizations, not 120 independently sampled trajectories.

Each route lasts 100 s, evaluated at 1,000 timestamps from 0.1 to 100 s. Position and velocity sensors are scheduled every 0.5 s. Position availability is continuous, interrupted over **[40, 46) s**, or interrupted over **[40, 60) s**. Windows include their start and exclude their end. Velocity remains available in every condition. The 40 s start was selected by motion phase, before errors were computed; it starts the first abrupt maneuver and lies within continuously varying smooth motion.

![Declared calibration and held-out trajectory families](assets/research/trajectory-families.png)

Constant-velocity variants differ in speed and direction. Smooth variants integrate sinusoidally varying velocity analytically, with different drift, amplitude, period, and phase. Abrupt variants use 1–4 s cubic smoothstep velocity ramps; their positions are exact integrals, so changes are finite and acceleration is continuous. Ramp timing and target velocities differ between variants. All equations and parameter values are in the protocol; truth is not obtained by numerically differentiating a drawn route.

The existing notebook simulator supplies position noise (axis SDs 1.6/1.1 m, correlation 0.35), velocity noise (SDs 0.25/0.35 m/s), and optional 1% position spikes (additional Gaussian SD 8 m per axis). Underlying Gaussian draws and spike offsets are shared across outage and contamination conditions. The same seeds also reuse noise streams across trajectory variants; those comparisons are correlated by design. Models and fusion methods receive identical recordings within each pair. Truth and injection labels enter simulation/evaluation only, never the estimator.

All primary comparisons use causal gated fusion with the existing 99% innovation threshold. Initial position/velocity means are zero with SDs 2 m and 2 m/s. Singer's initial acceleration SD equals its candidate stationary SD; CV's acceleration slots are deterministic zero. This is a common position/velocity prior, not an identical six-state covariance. Neither smoothing nor gate-threshold tuning is used.

## Calibration and sensitivity

Each family has nine candidates. The selection score is the **equally weighted mean of six cell medians**: three calibration paths × two availability conditions, each median over ten seeds. Candidates within 1e-12 m of the minimum tie; the earlier candidate wins (ascending q; ascending Singer SD then correlation time).

| CV-WNA q [m²/s³] | Calibration score [m] |
| ---: | ---: |
| 0.02 | 0.671318655 |
| 0.06 | 0.659178691 |
| 0.2 | 0.663470580 |
| 0.6 | 0.672299676 |
| 2 | 0.698173793 |
| 6 | 0.758068385 |
| 18 | 0.883459426 |
| 54 | 1.080823859 |
| 162 | 1.354556019 |

| Singer acceleration SD [m/s²] | Correlation time [s] | Calibration score [m] |
| ---: | ---: | ---: |
| 0.3 | 1 | 0.658770602 |
| 0.3 | 3 | 0.658348624 |
| 0.3 | 9 | 0.658105581 |
| 1 | 1 | 0.663371313 |
| 1 | 3 | 0.662829747 |
| 1 | 9 | 0.661423037 |
| 3 | 1 | 0.667095210 |
| 3 | 3 | 0.665952591 |
| 3 | 9 | 0.664781736 |

**Frozen choices:** CV q=0.06, score **0.65917869074540236 m**; Singer SD=0.3 m/s² and correlation time 9 s, score **0.65810558073657566 m**. The 0.001073 m score difference is small. Singer selects the lowest SD and longest correlation time in the declared grid, so its optimum is on both boundaries. The grid was retained as declared; this does not establish an optimum outside it. CV's optimum is interior. Singer's scores vary only from 0.658106 to 0.667095 m across its grid; CV is more sensitive over its broader numerical range.

![Calibration scores for every declared candidate](assets/research/calibration-sensitivity.png)

[Selection and freeze hashes](../research/results/selection.json) retain every score; [calibration records](../research/results/calibration.csv) retain all 1,080 runs. Equal candidate counts do not make the parameter spaces or effective prior families equivalent.

## Held-out accuracy and paired comparisons

The five labels distinguish calibration-selected configurations from the original fixed CV q=2, CV q=6, and Singer SD=1 m/s² / correlation time 3 s. Every row below is the median full-route position RMSE across **two variants × 20 paired seeds**; lower is better. Values are in metres.

| Motion family | Position availability | Calibrated CV | Calibrated Singer | Original CV q=2 | Original CV q=6 | Original Singer |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Constant velocity | Continuous | 0.627 | 0.636 | 0.651 | 0.697 | 0.640 |
| Constant velocity | 6 s outage | 0.642 | 0.650 | 0.656 | 0.710 | 0.657 |
| Constant velocity | 20 s outage | 0.711 | 0.714 | 0.736 | 0.775 | 0.724 |
| Smooth | Continuous | 0.636 | 0.634 | 0.651 | 0.698 | 0.640 |
| Smooth | 6 s outage | 0.645 | 0.649 | 0.656 | 0.710 | 0.657 |
| Smooth | 20 s outage | 0.712 | 0.717 | 0.736 | 0.775 | 0.724 |
| Abrupt finite | Continuous | 0.636 | 0.636 | 0.651 | 0.697 | 0.640 |
| Abrupt finite | 6 s outage | 0.645 | 0.650 | 0.657 | 0.709 | 0.657 |
| Abrupt finite | 20 s outage | 0.700 | 0.717 | 0.736 | 0.775 | 0.726 |

![Held-out accuracy for all five configurations](assets/research/heldout-model-comparison.png)

The predeclared overall score averages 18 equally weighted per-path/per-condition medians, rather than pooling all timestamps or taking a median of this table. Scores are **0.661646 / 0.666673 / 0.680986 / 0.727171 / 0.673492 m**, in table-column order. Calibration improves CV over q=2 by 2.8% and over q=6 by 9.0%; it improves Singer over its original setting by 1.0%. These are descriptive reductions in this score, not estimates of population-wide benefit.

Original Singer reduces this score by **1.1% versus original CV q=2** and **7.4% versus q=6**. After parameter tuning, Singer's score is **0.8% higher** than CV's, a difference of just **0.00502682115840325 m**. Neither ranking establishes universal model superiority.

Paired differences are formed **before aggregation**, matching trajectory, availability, and seed. Negative values favor calibrated Singer. An IQR is the 25th–75th percentile range of paired differences, not a confidence interval.

| Motion family | Position availability | Median Singer − CV [m] | Paired IQR [m] | Singer wins |
| --- | --- | ---: | --- | ---: |
| Constant velocity | Continuous | +0.0069 | [+0.0058, +0.0079] | 0.0% |
| Constant velocity | 6 s outage | +0.0068 | [+0.0054, +0.0077] | 0.0% |
| Constant velocity | 20 s outage | +0.0060 | [+0.0050, +0.0069] | 0.0% |
| Smooth | Continuous | -0.0022 | [-0.0095, +0.0056] | 62.5% |
| Smooth | 6 s outage | -0.0021 | [-0.0099, +0.0036] | 65.0% |
| Smooth | 20 s outage | +0.0017 | [-0.0139, +0.0124] | 47.5% |
| Abrupt finite | Continuous | +0.0017 | [-0.0039, +0.0113] | 37.5% |
| Abrupt finite | 6 s outage | +0.0064 | [-0.0025, +0.0120] | 30.0% |
| Abrupt finite | 20 s outage | +0.0113 | [-0.0117, +0.0253] | 45.0% |

Singer's small paired median advantages on smooth continuous/short-outage paths are about 0.002 m. There is no consistent advantage during the extended outage. It loses every constant-velocity full-route pair against calibrated CV and wins only 30–45% of abrupt-motion pairs. A difference of group medians need not have the same sign as the median of paired differences; the smooth short-outage case illustrates this. The data do not establish a broadly meaningful Singer advantage after calibration under these sensor conditions.

## Velocity, outage accuracy, coverage, and sharpness

Each entry below shows **calibrated CV / calibrated Singer**. Velocity and outage RMSE are medians of per-run vector RMSEs. Coverage and ellipse area are arithmetic means across runs. A dash denotes an undefined outage metric, never zero.

| Motion family | Positions | Velocity RMSE [m/s] | Outage RMSE [m] | Full-route coverage | Outage coverage | Mean ellipse area [m²] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Constant velocity | Continuous | 0.243 / 0.271 | — | 95.6% / 95.2% | — | 4.112 / 4.109 |
| Constant velocity | 6 s outage | 0.243 / 0.271 | 0.662 / 0.676 | 95.7% / 95.2% | 95.5% / 95.4% | 4.354 / 4.345 |
| Constant velocity | 20 s outage | 0.243 / 0.273 | 0.888 / 0.893 | 95.6% / 95.3% | 96.0% / 95.9% | 6.033 / 5.979 |
| Smooth | Continuous | 0.292 / 0.281 | — | 95.1% / 95.3% | — | 4.112 / 4.109 |
| Smooth | 6 s outage | 0.293 / 0.282 | 0.651 / 0.674 | 95.2% / 95.3% | 95.1% / 95.5% | 4.354 / 4.345 |
| Smooth | 20 s outage | 0.292 / 0.283 | 0.891 / 0.892 | 95.3% / 95.3% | 95.9% / 95.9% | 6.033 / 5.979 |
| Abrupt finite | Continuous | 0.297 / 0.317 | — | 95.2% / 95.2% | — | 4.112 / 4.109 |
| Abrupt finite | 6 s outage | 0.298 / 0.315 | 0.664 / 0.676 | 95.5% / 95.3% | 95.7% / 95.2% | 4.354 / 4.345 |
| Abrupt finite | 20 s outage | 0.299 / 0.317 | 0.870 / 0.888 | 95.5% / 95.3% | 96.2% / 95.9% | 6.033 / 5.979 |

Singer has worse paired velocity RMSE on 97.5% of abrupt-motion pairs and every constant-velocity pair. On smooth motion its paired velocity wins are 50% in every availability condition. Outage-specific position differences are mixed: Singer wins 10–25% of constant-velocity pairs, 47.5–55% of smooth pairs, and 50–55% of abrupt pairs. Full paired results, including IQRs, are in [paired-summary.csv](../research/results/paired-summary.csv).

![Accuracy, empirical coverage, and ellipse area](assets/research/heldout-uncertainty-and-sharpness.png)

Both calibrated models have full-route mean coverage near 95% (CV **95.1–95.7%**, Singer **95.2–95.3%**) and similar areas. The nominal 95% region is a **joint 2D ellipse at one timestamp**, not a simultaneous confidence band for the route. Coverage asks whether uncertainty regions contain truth often enough; accuracy asks how far estimates are from truth. Smaller area is greater sharpness, but is useful only alongside adequate coverage. Similar aggregate coverage can hide local miscalibration, and adaptive soft-gate covariance is not an exact Gaussian posterior.

The following examples were selected in the protocol: first held-out variant in each family, seed 300, extended position outage, both calibrated models. The display uses the same fixed 30–70 s window for all three examples; complete 0.1–100 s records remain available. Error is realized distance to truth; area describes reported uncertainty and need not follow error at each timestamp.

![Predefined outage error and uncertainty evolution](assets/research/predefined-outage-evolution.png)

## What does soft gating contribute?

Frozen calibrated models are compared using ordinary versus gated fusion on identical recordings, with either no injected position spikes or the existing 1% injection probability. Both continuous positions and the extended outage are tested. The clean condition still contains Gaussian noise and can contain surprising readings. Simulation labels are used only to measure downweighting, not to decide updates.

The table reports paired position-RMSE differences, **gated minus ordinary**. Each group has 40 pairs. “Worse” excludes ties within 1e-12 m; tiny clean-condition effects are shown with extra decimals.

| Motion family | Positions | Model | 1% spikes: median Δ [m] | Gating wins | Gating worse | No injections: median Δ [m] | Gating worse |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Constant velocity | Continuous | CV-WNA | -0.0791 | 95.0% | 5.0% | +0.000130 | 55.0% |
| Constant velocity | Continuous | Singer | -0.0786 | 95.0% | 5.0% | +0.000167 | 55.0% |
| Constant velocity | 20 s outage | CV-WNA | -0.0425 | 80.0% | 20.0% | +0.000000 | 45.0% |
| Constant velocity | 20 s outage | Singer | -0.0427 | 80.0% | 20.0% | +0.000000 | 45.0% |
| Smooth | Continuous | CV-WNA | -0.0787 | 92.5% | 7.5% | +0.000047 | 52.5% |
| Smooth | Continuous | Singer | -0.0784 | 95.0% | 5.0% | +0.000159 | 55.0% |
| Smooth | 20 s outage | CV-WNA | -0.0413 | 82.5% | 17.5% | +0.000000 | 47.5% |
| Smooth | 20 s outage | Singer | -0.0426 | 80.0% | 20.0% | +0.000000 | 45.0% |
| Abrupt finite | Continuous | CV-WNA | -0.0760 | 92.5% | 7.5% | +0.000140 | 55.0% |
| Abrupt finite | Continuous | Singer | -0.0776 | 95.0% | 5.0% | +0.000142 | 55.0% |
| Abrupt finite | 20 s outage | CV-WNA | -0.0424 | 80.0% | 20.0% | +0.000000 | 45.0% |
| Abrupt finite | 20 s outage | Singer | -0.0429 | 80.0% | 20.0% | +0.000000 | 45.0% |

![Paired soft-gating ablation, including unfavorable cases](assets/research/soft-gating-ablation.png)

With injections, median paired RMSE reductions range from **0.041–0.079 m**, but gating worsens **5–20%** of individual pairs. Median paired reductions in per-run 95th-percentile error range from **0.060–0.163 m**, and in 99th-percentile error from **0.112–0.426 m**. Tail-error outcomes also include losses and ties; [ablation-paired-summary.csv](../research/results/ablation-paired-summary.csv) reports them for every group.

Without injections, median RMSE changes range from zero to **+0.000167 m**, and gating worsens **45–55%** of pairs. Median paired changes in both tail metrics are zero in every clean group, although individual changes occur. Gating is therefore not a general improvement to ordinary Gaussian fusion.

Across contaminated groups, ordinary fusion covers truth at **90.9–92.8%** of timestamps on average, compared with **95.1–95.6%** for gating. Without injections both are around **95.5–96.0%**. The gate downweights **79.6–85.0%** of available injected readings and about **0.9–1.1%** of available nominal readings in contaminated groups. Fractions pool counts within a reporting group; runs with no injections retain undefined per-run injected fractions. Downweighting is not confirmation of a sensor fault, and downweighted finite observations are still used.

## Metrics, implementation, and reproduction

[The research runner](../research/run_experiment.py) loads the actual validated notebook definitions once through [the existing test loader](../tests/notebook_loader.py). It adds analytic trajectories, experiment orchestration, and evaluation; it does not duplicate the filtering engine or launch the explorer. It preserves the notebook's simulator, update order, covariance calculations, and soft gate.

Position RMSE is `sqrt(mean(||estimated_position - truth_position||²))`; velocity RMSE uses the same vector definition. Outage RMSE and coverage use all evaluation timestamps inside the declared outage, not only scheduled sensor times. Coverage checks squared Mahalanobis distance against `chi2_2(0.95) = -2 log(0.05)`. Mean area is `mean(pi * chi2_2(0.95) * sqrt(det(P_xy)))`. Tail errors use linear-interpolated quantiles. Undefined metrics remain empty CSV fields / JSON null. CSV values retain 17 significant digits.

From the repository root, using an external environment and cache:

```bash
RESEARCH_WORK=$(mktemp -d)
python3.12 -m venv "$RESEARCH_WORK/env"
source "$RESEARCH_WORK/env/bin/activate"
python -m pip install -r requirements-test.txt
python -m pytest -q
python research/run_experiment.py --stage calibration \
  --cache-dir "$RESEARCH_WORK/cache" --output "$RESEARCH_WORK/results"
# selection.json is frozen before the next command reads held-out observations.
python research/run_experiment.py --stage evaluation \
  --cache-dir "$RESEARCH_WORK/cache" --output "$RESEARCH_WORK/results"
python research/plot_results.py \
  --results "$RESEARCH_WORK/results" --output "$RESEARCH_WORK/figures"
```

These commands write new results and figures outside the repository, preserving published files even if another environment produces roundoff differences. The runner's default output is `research/results/` and the plotter's is `docs/assets/research/`; omit output overrides only for an intentional refresh. **Use a fresh external cache and output directory whenever you switch computational environments**, including Python or numerical-library versions. Existing cache guards check protocol, runner, and notebook hashes, not environment versions; reusing a cache could silently reuse previous-environment metrics. A new output directory also keeps a previous frozen selection separate. Use a fresh cache for timing reproduction. The cache stores reusable metrics plus predefined example time series. `--stage all` performs the same calibration-then-evaluation sequence. Requirements are not pinned; tested core versions were Python 3.12.2, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2, SciPy 1.18.1, and pytest 9.2.0.

Actual execution produced **1,080 calibration + 1,800 primary held-out + 1,920 ablation = 4,800 logical records**. There were **4,320 unique filter runs**: 1,080 calibration, 1,800 primary, and 1,440 additional ablation runs; 480 contaminated gated results were reused. Calibration took **14.446 s**, evaluation **49.070 s**, total **63.516 s** wall time for the two invocations. Timed filter-plus-metric evaluation totaled 55.220 s. These are observations from one environment, not performance guarantees. [Provenance](../research/results/provenance.json) records hashes, versions, exact timing, and counts.

### Validation evidence

The **39 existing mathematical tests** and **13 focused research tests** passed. New checks cover analytic position/velocity consistency, finite maneuver ramps, seed/split separation, paired recordings, masks, metric formulas, absence of truth/labels at the estimator boundary, deterministic calibration and ties, complete Cartesian records, and paired/count aggregation. With a 1e-4 s central-difference step, maximum position-derivative versus velocity errors were 9.67e-11 m/s (CV), 1.44e-10 m/s (smooth), and 1.20e-8 m/s (abrupt); maximum velocity-derivative versus acceleration errors were 0, 2.11e-11, and 4.79e-8 m/s², respectively. Finite-difference truncation is included in the test tolerances.

A separate standard-library audit recomputed all calibration scores, summary tables, paired differences, pooled gate fractions, and predefined example metrics directly from CSV records, without importing runner aggregation functions. It checked **34,207 numerical values**. Maximum absolute difference was **7.11e-15 m²** in an ellipse-area mean; maximum relative difference was **4.36e-16**. Paired medians, IQRs, win/tie fractions, and pooled downweight fractions matched exactly. All 6,000 example rows, paired recording hashes, expected record combinations, undefined values, protocol/selection freeze, and provenance hashes passed. [Audit evidence](../research/results/validation.json).

All six new figures were visually reviewed for readable labels, legends, ranges, and unfavorable outcomes. Original scientific assets, benchmark files, notebook, and numerical code retain their accepted hashes. The accepted Phase 3 complete notebook/explorer validation is reused; this extension does not rerun or change that application.

### Independent reproduction and recording hashes

The accepted independent review, reported by the project author, reproduced **all 4,320 unique filter runs and 4,800 logical records from a fresh cache**. All **12 numerical CSV files** agreed within float64 roundoff, with a maximum reported numerical discrepancy of approximately **8.08e-14** across their numeric fields, exact coverage agreement, and identical parameter selections and scientific conclusions. This is separate evidence from the within-environment aggregation audit above; the final documentation review reused it rather than repeating the complete experiment.

Recording hashes differed across numerical environments for smooth and abrupt trajectories, while **paired recording identity within each environment remained exact**. These hashes encode numerical array bytes, so roundoff in analytic trajectory evaluation can change a hash even when the recordings and results agree numerically. Likewise, 17-digit CSV output preserves small floating-point differences and need not be byte-identical. Verify the frozen protocol and implementation hashes, then compare numerical values, undefined masks, coverage, selections, and pairing within each environment. Cross-environment hash equality is not required for numerical reproducibility.

### Reproducing the README summary figures

The two concise README figures are a presentation summary of the published results. Generate them without running either experiment:

```bash
python scripts/plot_readme_summaries.py
# Optional: keep regenerated images outside the checkout.
python scripts/plot_readme_summaries.py --output /tmp/kalman-summary-figures
```

The [separate plotter](../scripts/plot_readme_summaries.py) reads only [heldout-overall.csv](../research/results/heldout-overall.csv) and [ablation.csv](../research/results/ablation.csv), using the existing runtime dependencies. It prints the source scores and full-precision paired summaries. It does not import the numerical engine, tune parameters, or modify result files.

- [Original versus tuned model performance](assets/research/model-tuning-summary.png) shows all five scores on the same held-out dataset. Each score is the equal mean of 18 per-path/per-availability median position RMSEs, not a pooled timestamp RMSE. The labeled linear axis is restricted to the score range; CV q=6 is a secondary dashed reference.
- [Effect of robust gating](assets/research/gating-summary.png) pairs ordinary and gated estimates by trajectory, availability, seed, configuration, model label, and spike probability. The plotter rejects missing/duplicate method pairs and mismatched recording hashes. It computes **gated minus ordinary** RMSE before pooling comparisons; negative values mean improvement. Ties have absolute difference at most 1e-12 m, consistent with the existing subgroup summaries.

Each condition pools **480 pairs**: two tuned models × six paths × two position-availability conditions (continuous / extended outage) × 20 seeds. The two models reuse 240 recordings per condition; shared noise streams also correlate paths and availability conditions. These are descriptive comparisons, not independent trials. This pooled presentation supplements the original subgroup analysis above and does not change the protocol or results.

| Position-spike condition | Median paired change [m] | Improved | Worsened | Tied |
| --- | ---: | ---: | ---: | ---: |
| No injections | +0.0000035855744380253185 | 148/480 (30.8%) | 240/480 (50.0%) | 92/480 (19.2%) |
| 1% injection probability | -0.06186923442619946 | 419/480 (87.3%) | 61/480 (12.7%) | 0/480 (0.0%) |

An independent CSV calculation reproduced the counts and medians above. Rebuilding the five overall scores from the per-run held-out records agreed within 1.11e-16 m. These checks use accepted results; no new filter runs are needed.

### Artifact inventory

| Location | Contents |
| --- | --- |
| `research/protocol.json`, `protocol.sha256` | Frozen design and integrity checksum. |
| `research/run_experiment.py`, `plot_results.py` | Notebook-backed runner and static figure exporter. |
| `research/results/calibration.csv`, `calibration-scores.csv`, `selection.json` | Every calibration run, scores, chosen parameters, and freeze hashes. |
| `research/results/heldout.csv`, `ablation.csv` | Full-precision per-run results and recording identifiers. |
| `research/results/*-summary.csv`, `*-trajectory-summary.csv`, `heldout-overall.csv` | Family/path aggregates, paired statistics, and equal-cell scores. |
| `research/results/outage-timeseries.csv` | All 6,000 rows for the predefined examples. |
| `research/results/protocol-lock.json`, `provenance.json`, `validation.json` | Execution, integrity, and independent-audit evidence. |
| `tests/test_research.py` | Focused extension regression tests. |
| `docs/assets/research/` | Six original PNGs: trajectories, calibration, held-out accuracy, uncertainty/sharpness, gating, outage evolution (1.05 MB combined); all preserved. |
| `scripts/plot_readme_summaries.py` | CSV-only exporter for the two README summary figures. |
| `docs/assets/research/model-tuning-summary.png`, `gating-summary.png` | New presentation summaries: 1440×784 and 1440×656 pixels (196,273 bytes combined). |

## Interpretation and limitations

These new experiments qualify, rather than replace, the original route's fixed-parameter findings. On the new routes Singer beats the original CV settings in aggregate, while calibration makes CV competitive or slightly better. Small smooth-motion advantages do not translate into a consistent extended-outage advantage. Frequent, relatively precise velocity measurements remain available throughout, which constrains drift and limits how strongly position outages distinguish motion models.

The study covers only three designed families, two held-out variants per family, a finite parameter grid, fixed sensor assumptions, and one common parameter-selection objective. It does not isolate every possible effect of motion dynamics, acceleration priors, or model bandwidth. Correlated sensor realizations and temporally correlated errors are not independent statistical samples. No confidence intervals, broad significance claims, real-world validation, or safety-critical performance claims follow from these results. Singer's boundary selection warrants caution, not post-test grid expansion. Calibration used contaminated gated observations; the clean/ordinary ablation intentionally does not retune parameters. A different observation schedule, noise scale, route distribution, or objective could change the ranking. No scenarios beyond the declared protocol, frontend changes, or deployment were introduced.
