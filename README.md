<div align="center">

# Who Spends on Health Care?
### Demographics, Access, and Machine Learning in MEPS 2022

**How do age, sex, race, income and access to care relate to what U.S. adults spend on health care — once health itself is held fixed?**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-1B7F3B)
![SHAP](https://img.shields.io/badge/SHAP-0.44-8A2BE2)
![Data](https://img.shields.io/badge/data-MEPS%20HC--243%20(2022)-012169)
![Course](https://img.shields.io/badge/Emory-ECON%20442-F2A900)

**Eshan Momin · Zach Etizioni · Amulya Arora**

*ECON 442 · Machine Learning for Economics · Emory University · Fall 2026*

</div>

---

## 📌 Key findings

1. **Age differences are mostly health.** Adults 65+ spend 3× what 18–34s do, but only 1.2× at equal health.
2. **Race gaps persist at equal health, income and coverage.** Black adults spend about 65% less and Hispanic adults about 73% less than White adults. The gaps narrow after 65 but remain.
3. **Insurance matters most.** Uninsured adults spend about 96% less than high-income privately insured adults at equal health.

> ⚠️ Cross-sectional data: these are **associations, not causal effects**.

---

## Data

**MEPS 2022 Full-Year Consolidated File (HC-243)**: 17,387 adults 18+, survey-weighted. Outcome: total health spending, modeled as log(1 + $). Health controls: self-rated physical and mental health plus six diagnosed conditions.

## Demographics, overall and by profile

Profiles come from K-means (K = 5) on age, sex, family, income, education, employment and access to care. **Race and health are not used to build them.** Survey-weighted.

| | All adults | High-income private | Middle-income private | Low-income mixed | Public, older & poor | Uninsured |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Share of adults | 100% | 40% | 24% | 10% | 19% | 8% |
| N (unweighted) | 17,387 | 5,907 | 3,758 | 1,977 | 4,398 | 1,347 |
| Age, mean | 48.1 | 46.8 | 42.9 | 50.9 | 59.7 | 39.5 |
| Age 65+ | 23% | 15% | 13% | 34% | 54% | 1% |
| Female | 51% | 48% | 51% | 57% | 59% | 40% |
| NH White | 61% | 70% | 57% | 56% | 58% | 37% |
| NH Black | 12% | 9% | 15% | 15% | 14% | 11% |
| Hispanic | 18% | 11% | 19% | 22% | 18% | 44% |
| NH Asian | 7% | 8% | 5% | 4% | 7% | 4% |
| Married | 50% | 66% | 46% | 36% | 37% | 37% |
| Education, mean years | 13.6 | 14.8 | 13.5 | 12.6 | 12.5 | 12.0 |
| Employed | 68% | 83% | 81% | 51% | 22% | 76% |
| Income < 200% FPL | 25% | 0% | 9% | 100% | 53% | 44% |
| Private insurance | 67% | 97% | 90% | 50% | 9% | 0% |
| Public only | 25% | 3% | 10% | 50% | 91% | 0% |
| Uninsured | 8% | 0% | 0% | 0% | 0% | 100% |
| Usual source of care | 70% | 74% | 66% | 74% | 78% | 29% |
| Fair/poor health | 12% | 7% | 10% | 18% | 24% | 9% |
| Chronic conditions, mean | 1.0 | 0.8 | 0.8 | 1.2 | 1.6 | 0.4 |
| **Mean spending** | **$7,762** | $7,949 | $6,156 | $9,063 | $11,359 | $1,278 |

## Results

**Spending by age, insurance type and race** (log scale). Uninsured adults spend far less at every age.

![Spending by age](output/figures/rev_age_profiles.png)

**Race by age group, health-adjusted.** Black and Hispanic adults spend less than White adults at every age; the dollar gap is small after 65.

![Race by age group](output/figures/rev_race_by_agegroup.png)

**Double ML.** One model with 4 profile dummies (reference: high-income private) and race dummies (reference: NH White); health adjusted flexibly with LASSO or random forest, 5-fold cross-fitting.

![Joint DML](output/figures/rev_dml_joint.png)

| % gap in typical spending | Raw | DML (random forest) |
|---|:-:|:-:|
| Uninsured | −97% | −96% |
| Public, older & poor | +64% | −37% |
| NH Black vs White | −68% | −65% |
| Hispanic vs White | −81% | −73% |

---

## Reproduce

```bash
pip install -r requirements.txt
python code/01_prepare_data.py
python code/18_age_race_dml.py        # age plots, age-group results, profiles, DML (~4 min)
python code/19_demographics_table.py  # demographics table
```
Earlier exploratory scripts (prediction, SHAP, KNN) remain in `code/` but are not part of the main results.

## Caveats
- Associations, not causal effects. Income and insurance are partly downstream of race, so the adjusted gap is not "the effect of race."
- K-means gives each adult one profile; adults between profiles have noisy labels.
- Health controls are coarse; spending is self-reported.
