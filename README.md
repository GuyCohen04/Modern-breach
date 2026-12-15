# Anatomy of the Modern Breach

**Live write-up:** https://guycohen04.github.io/Modern-breach/

An analysis of the [VERIS Community Database](https://github.com/vz-risk/VCDB) (VCDB), the public security-incident dataset maintained by Verizon's RISK team. It asks two questions:

1. How many confirmed breaches involve the **human element** (error, privilege misuse or social engineering), and how does that differ by industry?
2. Can a victim's **industry and size alone** predict whether its breach will be human-driven?

## Results (2010–2019 confirmed breaches, n = 5,577)

| | |
|---|---|
| Breaches involving the human element | **64%** |
| Highest-risk sectors | Public Admin (85%), Healthcare (76%) |
| Lowest-risk sectors | Information (36%), Retail (28%) |
| Logistic regression, held-out AUC | **0.76** (30% test set, n = 1,674) |
| Strongest predictors (odds ratio vs. baseline) | Public Admin 4.8×, Healthcare 3.0×, Retail 0.37× |

![Actions](figures/fig1_actions.svg)
![Odds ratios](figures/fig3_odds.svg)

## Method

- **Data:** VCDB CSV export, downloaded December 2026 (11,730 incidents).
- **Confirmed breach:** `attribute.confidentiality.data_disclosure = Yes`.
- **Human element:** the breach involves at least one Error, Misuse or Social action.
- **Analysis window:** 2010–2019. Earlier years are sparse, and most records after 2022 are recent additions encoded with AI assistance.
- **Model:** logistic regression on sector (NAICS), organization size and year. statsmodels for odds ratios and p-values, scikit-learn for the held-out AUC.

## Limitations

- VCDB is built from **publicly reported** incidents, not a random sample. Sectors with mandatory breach reporting (healthcare, government) surface more of their error and misuse incidents, which inflates their human-element share.
- The model is **observational**: it shows which victim profiles go with human-element breaches, not that industry or size causes them.
- VCDB keeps growing, so a newer export will move the numbers slightly.

## Reproduce

```bash
pip install -r requirements.txt
# put the VCDB CSV export at data/vcdb.csv (not committed, ~190 MB)
jupyter notebook analysis.ipynb      # or: python analysis.py
```

`analysis.ipynb` is the same code as `analysis.py`, saved with its outputs.

---
Guy Cohen · MS Cybersecurity, Yeshiva University · BSc Statistics, Queen's University
