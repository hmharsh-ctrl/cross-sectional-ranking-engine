# Cross-Sectional Propensity & Stock-Ranking Engine

A single cross-sectional learning-to-rank engine for Indian equities (Nifty 500). On each date it scores every eligible stock; the ranked score is the conviction ordering, and a rolling Platt calibration of the same score gives a per-name probability of out-performing the cross-sectional median over the next 21 trading days. An Information Coefficient (IC) layer measures out-of-sample skill. The engine is ensembled, tuned under purged cross-validation, conformalised, and run through an agent-style pipeline with hash-chained audit, lineage, PII scan and model cards.

> Research artefact. Not investment advice and not a price forecast.

## Headline results (TEST: Feb 2022 - Oct 2026)

| Metric | Value |
|---|---|
| Ensemble rank IC / IC-IR | 0.0356 / 0.451 |
| Non-overlapping t-statistic | 2.77 |
| Out-of-time ECE (rolling Platt) | 0.006 |
| Conformal coverage (target 0.80) | 0.799 |
| Top-30 overlay net IR at 25 bps | 0.40 (t = 0.84) |
| Python vs R cross-check | 50 / 50 comparisons pass |

The signal is small and cost-sensitive: net IR is about zero at 50 bps. See the main report for limitations (survivorship-biased universe, price-and-volume features only).

## Repository layout

| Path | Contents |
|---|---|
| `stocks.py` | Build Nifty 500 universe, download prices, data-quality report |
| `feature.py` | Point-in-time features, eligibility filters |
| `day4.py` | Labels, Fama-MacBeth, composite baseline, rank IC |
| `day5.py` | Calibration (Platt / isotonic), reliability, SHAP |
| `day6.py` | Learning-to-rank (pointwise / pairwise / listwise), purged CV |
| `day7.py` | IC analytics: decay, sectors, signal blending |
| `day8.py` | Split and Mondrian conformal, BH selection |
| `day11.py`, `day11b.py` | Ensembling, stacking, rolling calibration |
| `day12a_hpo.py`, `day12b.py` | Optuna HPO, feature stability, robustness, champion-challenger |
| `day13_backtest.py` | Decile test, overlay, transfer coefficient, Fundamental Law, Monte Carlo |
| `agent.py`, `compliance.py` | Agent pipeline, guardrails, audit chain, lineage, PII scan, model card |
| `infra/` | AWS design as code (CloudFormation, Step Functions, Glue job). Written, not deployed |
| `export_for_r.py`, `replicate.R` | R replication and Python-R cross-check |
| `build_excel_workbook.py`, `vba/` | Excel validation workbook and VBA functions |
| `outputs/` | All result tables and charts cited in the report |
| `audit/`, `lineage/`, `model_cards/`, `lake/` | Governance artefacts and published scores |
| `models/` | Trained model files |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

R (for the cross-check): `install.packages(c("tidyverse","data.table","lmtest","sandwich","broom"))`

## Reproducing the results

Run from the project root, in order:

```bash
python stocks.py                 # data (5-10 min; needs internet)
python feature.py
python day4.py
python day5.py
python day6.py
python day7.py
python day8.py
python day11.py
python day11b.py
python day12a_hpo.py
python day12b.py
python day13_backtest.py
```

Agent pipeline and audit:

```bash
python agent.py run --run-date 2026-06-30 --approve publish_scores --approver "<your name>"
python agent.py reproduce --run-date 2026-06-30
python agent.py demo-guardrails
```

R and Excel cross-check:

```bash
python export_for_r.py
Rscript replicate.R
python build_excel_workbook.py
```

The VBA module in `vba/ValidationFunctions.bas` must be imported into the workbook, which is then saved as `.xlsm`.

## Validation discipline

- Forward labels use only future prices; features use only data known at date t.
- 21-day embargo between train and validation blocks; TEST is never used for fitting, calibration or tuning.
- Significance uses the non-overlapping t-statistic (the naive daily t is about 4.6x inflated by label overlap).
- Calibration is rolling and embargoed because a static map inverted after 2021.

## Known limitations

- Universe is today's Nifty 500 constituents (survivorship bias); no point-in-time fundamentals.
- Skill is concentrated in smaller, less liquid names; transfer coefficient is about 0.5.
- AWS infrastructure is written as code but was not deployed to a live account.
- Raw price data and the large R input files are not in the repository; regenerate them with `stocks.py` and `export_for_r.py`.

## Deliverables

Main report, gamification design document, presentation and the Excel workbook are provided separately in the submission drive.

Zetheta Algorithms Private Limited - CIN U62012MH2023PTC410415 - Strictly Private and Confidential