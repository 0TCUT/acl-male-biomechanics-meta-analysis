# Data and code: male-specific meta-analysis of ACL injury-prevention biomechanics

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25722214.svg)](https://doi.org/10.5281/zenodo.25722214)

Data and analysis code for the systematic review and meta-analysis
*The Effect of Injury Prevention Methods on the Biomechanical Metrics Related to Anterior Cruciate Ligament Injuries in Males: A Systematic Review and Meta-analysis* (PROSPERO CRD42024628613).

The review examined whether prevention-oriented interventions change three-dimensional knee
mechanics and ground reaction forces in healthy adult men during landing and cutting.

## Contents

| File | Description |
|---|---|
| `ACL_Male_Meta_Analysis_Data.xlsx` | All 93 male-specific extracted rows (source citation, table, page, original variable, sampling instant, unit, mean, SD, sample size, sign orientation), the cohort-level dataset (8 cohorts, 194 men; Table S7), and pooled, subgroup, sensitivity and leave-one-cohort-out results. The `README` sheet is the data dictionary. |
| `run_meta_analysis.py` | Self-contained Python 3 script that reads `Extracted_Source_Data` and reproduces every reported estimate and forest plot (Hedges' g; DerSimonian-Laird random effects and inverse-variance fixed effect). |
| `requirements.txt` | Python dependencies. |

## Reproduction

```bash
pip install -r requirements.txt
python run_meta_analysis.py --excel ACL_Male_Meta_Analysis_Data.xlsx --outdir reproduced_output
```

Expected primary results (random effects, Hedges' g with 95% CI):

| Outcome | Cohorts | Men | g (95% CI) |
|---|---|---|---|
| Knee flexion angle | 8 | 194 | 0.34 (0.06, 0.62) |
| Knee sagittal moment | 6 | 128 | -0.01 (-0.34, 0.31) |
| Knee valgus moment | 3 | 75 | 0.15 (-0.20, 0.49) |
| Peak vertical GRF | 3 | 53 | -0.72 (-1.30, -0.14) |
| Peak posterior GRF | 3 | 61 | -0.40 (-0.92, 0.12) |
| Knee valgus angle | 2 | 58 | not pooled (< 3 cohorts) |

## Note on an earlier data record

An earlier Figshare record (10.6084/m9.figshare.30050269.v1, `meta_data.xlsx`) contained female
cohorts that were later excluded and mixed-sex values for one trial. It does not match the
manuscript and is superseded by this repository.

## Licence

Data (`ACL_Male_Meta_Analysis_Data.xlsx`): CC BY 4.0. Code (`run_meta_analysis.py`): MIT. All values are summary statistics extracted
from published studies; no individual participant data are included.

## Citation

Archived on Zenodo: https://doi.org/10.5281/zenodo.25722214. See `CITATION.cff`.
