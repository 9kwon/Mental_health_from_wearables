# Mental health assessments through the integration of self-report and objective measures

This repository contains a privacy-safe analysis script derived from the manuscript:

`Enhancing the Accuracy of Mental Health Assessments through the Integration of Self-Report and Objective Measures`

Raw participant-level data are not included in this repository because of privacy and IRB restrictions. The public materials focus on the core modeling workflow and analysis design.

## Related Article

- Kwon, N., Lee, D., Hwang, S., Yang, S., Youn, I., Moon, H.-J., and Han, S. (2025). *Enhancing the accuracy of mental health assessments through the integration of self-report and objective measures: A convergence study utilizing biosignals and 14-day wearable data*. Acta Psychologica, 259, 105432.
- Article page: <https://www.sciencedirect.com/science/article/pii/S0001691825007450>
- DOI: <https://doi.org/10.1016/j.actpsy.2025.105432>

## Included

- `scripts/02_hierarchical_regression.py`: core hierarchical regression workflow used for the manuscript
- `requirements.txt`: minimal Python dependencies

## Not Included

- raw survey responses
- identifiable screening data
- demographic summary scripts
- wearable or ECG raw time series
- notebook outputs containing participant information

## Recommended Repository Layout

```text
phq9-public-analysis/
  scripts/
    02_hierarchical_regression.py
  results/
  requirements.txt
  .gitignore
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/02_hierarchical_regression.py --data-dir C:\path\to\private-data --out-dir results\hierarchical_regression
```

## Notes

- The script assumes that private CSV files are stored outside this repository and have already been de-identified and filtered to the intended analysis sample.
- Some predictors in the original notebooks were already numerically encoded. If your private files store them as strings, the public script converts categorical values to integer codes before fitting the regression models.
- The screening notebook and demographics notebook were intentionally excluded from this public package because they were closer to sensitive data handling and descriptive participant profiling.

## Suggested Next Git Steps

```bash
git commit -m "Initial public analysis release"
```
