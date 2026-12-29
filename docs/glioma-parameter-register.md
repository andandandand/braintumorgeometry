# Six-field parameter register for the synthetic benchmark

**Version 1 · Accepted for synthetic verification in [Round 7](glioma-benchmarks-round-7.md) on 29 December 2026.** Use this register with the [six-field reference equations](glioma-solver-round-6.md). These inputs define a reproducible numerical experiment. They have no patient-specific calibration. No six-field run has validated them.

Record the register version, exact input values, overrides and source revision with each run. Keep version 1 unchanged when testing alternatives. Assign a new version if the reference values change. Retain the original results and record the reason for the change before examining the new outcome.

## What the sources establish

| Source | Value in the source | Permitted interpretation in this design |
|---|---|---|
| [Previous scalar experiment](../glioma_twin/README.md#model-choices-and-controls) | Net growth 0.025/day, brightness-derived diffusion 0.03–0.12 mm²/day | Reproduce the legacy comparator. A net rate cannot directly specify a birth rate in an explicit birth-and-death model. |
| [Martínez-González et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3510407/) | Oxygen diffusion $10^{-5}$ cm²/s, phenotype transition times 1 h and 96 h | The diffusion coefficient converts to 86.4 mm²/day. Use it in a transient numerical comparison. The authors distinguish normoxic and hypoxic populations. Their times cannot determine our P/I transition rates or the daily patch clock. |
| [Hawkins-Daarud et al., Table 2](https://www.frontiersin.org/journals/oncology/articles/10.3389/fonc.2013.00066/full) | Fluid diffusion $0.77\times10^{-3}$ mm²/s, assumed reabsorption $0.3\times36$ per day | The resulting 66.528 mm²/day and 10.8/day form a fast-fluid stress case. Diffusion was based on an apparent diffusion coefficient. Reabsorption was a model assumption. |
| [Stensjøen et al., pretreatment MRI study](https://pubmed.ncbi.nlm.nih.gov/25758748/) | A median specific volume growth rate of 1.4% per day and an equivalent doubling time of 49.6 days across 106 patients | Compare only with a compatible MRI observation model and observation intervals. This cohort statistic does not measure our P division rate or external viable burden. |

Use 86,400 s/day and 100 mm²/cm². Preserve the source definition when changing units. A normalized oxygen level of 0.4 has no specified conversion to a partial pressure in mmHg.

## Accepted synthetic inputs

All entries in the next three tables are **assumed benchmark settings** unless explicitly marked as inherited. They are fixed across a paired comparison. The listed alternatives are discrete stress tests, with no sampling weights or claims about a population. Test one mechanism at a time before considering interactions. Source-specific distributions remain unassigned until the variable, time scale and measurement process agree with our model.

### Initial state · Q66

For baseline viable occupancy $C_0$, use $I_0=rC_0$, $P_0=(1-r)C_0$ and $N_0=n(1-C_0)$. The table specifies values for a synthetic phantom patterned after the three annotation classes. Only the viable-density profile uses [legacy illustrative levels](../glioma_twin/prepare.py). For later private comparisons keep the actual stored $c_0$ including its smoothed transitions and tail.

| Phantom region | Nominal viable fraction before smoothing | Infiltrating share $r$ | Necrotic share of remaining capacity $n$ | Initial fluid index $E_0$ |
|---|---:|---:|---:|---:|
| Enhancing region | 0.80 | 0.25 | 0.02 | 0.15 |
| Peritumoral abnormality | 0.18 | 0.75 | 0 | 1.00 |
| Necrotic core | 0.025 | 0.50 | 0.85 | 0.10 |
| Other tissue, including any viable tail | 0 before smoothing | 0.50 | 0 | 0 |

Fractions must lie in $[0,1]$. E is a nonnegative relative index. Set $V_0=V_b$ in tissue and solve for $O_0$. Initial oxygen variations then reflect consumption and attenuation of supply even with constant vascular abundance. Exterior voxels carry no tissue state. For a sensitivity check, hold $C_0$ fixed and use $r=0.5$ everywhere. A separate test can perturb $r$ and $n$ coherently within each region. Varying $r$ changes P and I in opposite directions and leaves total viable occupancy invariant.

### Population dynamics and switching · Q67, Q70–Q72

| Quantity | Working unit | Version 1 reference | Separate check or admissible range |
|---|---|---|---|
| P division coefficient $\rho$ | day⁻¹ | 0.04 | 0.02 and 0.08. Set to zero for transfer tests. |
| I mobility $D_I$ | mm²/day | 0.05 and 0.15 on the two synthetic tissue classes | A homogeneous 0.10 control. Keep the original grouping map frozen when changing mobility. |
| Oxygen scale $K_g$ in growth | relative oxygen | 0.25 | Require positive values. Normalize $g(O)=(1+K_g)O/(K_g+O)$ so $g(1)=1$. |
| Base P-to-I and I-to-P rates $a_0,b_0$ | day⁻¹ | 0.10 each | In a neutral transfer test, $1/(a_0+b_0)=5$ days. Vary both together to 0.05 or 0.20 for a time-scale check. |
| Maximum death rates $d_{P,\max},d_{I,\max}$ | day⁻¹ | 0.10 each | Set both to zero in closed exchange tests. A common maximum avoids assuming a survival advantage. |
| Death midpoint $K_d$ and exponent $p$ | relative oxygen and dimensionless | 0.15 and 4 | Positive and $K_d<K_s$. Check half-maximum death at $O=K_d$. |
| Necrotic clearance $\lambda_N$ | day⁻¹ | $\ln(2)/28$ | A 28-day half-life. Also test zero clearance and a 14-day half-life. |
| Oxygen cue midpoint $K_s$ and exponent | relative oxygen and dimensionless | 0.40 and 4 | Use $z(O)=K_s^4/(K_s^4+O^4)$. Check $z(K_s)=0.5$. |
| Direct oxygen gain $\gamma$ | dimensionless | 0.5 | Require $0\le\gamma<1$. Set to zero for the patch-only oxygen experiment. |
| State contrast $\epsilon$ | dimensionless | 0.5 | Require $0\le\epsilon<1$. Also test zero contrast and 0.25. Derive correction bounds anew for each contrast. |
| Patch hazard intercept and cue weights | day⁻¹ | 0.035 plus 0.10 per unit of each of three cues | The intercept is inherited from the [scalar CA](../glioma_twin/growth.py). Cue weights are synthetic. Disable one cue per ablation. |

The largest possible daily hazard in this candidate is 0.335/day, so the one-day switch probability is bounded by $1-\exp(-0.335)$, about 28.5%. The patch hazard governs a stochastic regime change. The rates $a,b$ govern continuous mass transfer. They use distinct clocks and units of interpretation.

### Oxygen, vessels and fluid · Q68–Q69

| Quantity | Working unit | Version 1 reference | Separate check or admissible range |
|---|---|---|---|
| Oxygen length scale $\ell_O=\sqrt{D_O/s_O}$ | mm | 2 | Test 1 and 4. Resolve the length scale on the refined grid. |
| Consumption-to-supply ratios $u_P=q_P/s_O$, $u_I=q_I/s_O$ | dimensionless | 1 and 0.5 | Nonnegative. Test equality at 1. |
| Oxygen consumption scale $K_O$ | relative oxygen | 0.1 | Require positive values. |
| Baseline vascular abundance $V_b$ | normalized abundance | 0.4 | Require $0<V_b\le1$ in tissue. |
| Perfusion attenuation $\alpha,\beta$ | dimensionless | 1 each | Set both to zero to isolate supply attenuation. |
| Return to baseline $k_b$, angiogenic response $k_a$, vascular loss $k_v$ | day⁻¹ | 0.03, 0.05, 0.04 | Nonnegative. Set all three to zero to hold V fixed. |
| Fluid diffusivity $D_E$ and clearance $\lambda_E$ | mm²/day and day⁻¹ | 1 and 0.25 | Also run the sourced fast-fluid case above. Test zero source with known exponential decay. |
| Leakage scale $k_e$ and oxygen gain $\chi$ | fluid-index units/day and dimensionless | 0.25 and 1 | Nonnegative. Set $k_e=0$ to disable leakage. |

The steady oxygen equation is unchanged when $D_O,s_O,q_P,q_I$ are all multiplied by one positive constant. Estimate only combinations that the observations can distinguish. For a **transient test only**, combining the sourced $D_O=86.4$ mm²/day with the assumed 2 mm length gives $s_O=21.6$ per day. Derive both consumption rates using the same scale. These derived values are dependent. A transient comparison must also vary the absolute relaxation time because a static solution cannot identify it.

For the fast-fluid test, a source-free half-life is $\ln(2)/10.8$ days, about 1.54 hours. The six-face explicit diffusion restriction for an isotropic 1 mm grid is at most $1/(6\times66.528)$ day, about 3.61 minutes, or at least 400 substeps per day for diffusion alone. An implicit step addresses stability. Resolving the early transient still requires time refinement.

## Before any patient-specific interpretation

Record a version, source, applicable population, original units, conversion, evidence status, admissible range, chosen distribution or fixed setting and dependence group for every entry. Include any initialization and parameter draws in the replay record. A coefficient supported only by an unrelated model remains a scenario. Do not select settings for reproducing the historical threshold reversal, making an attractive animation or increasing the M2 minus M4 contrast.
