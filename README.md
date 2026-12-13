# Car insurance risk pricing

**[Open the live demo](https://nk-211.github.io/car-insurance-pricing/)**

**If every driver pays the same price, who pays too much?**

A model built on 67,856 real Australian car policies ranked them by risk. On policies it had not seen, the 10% priced highest had about **1.9 times** the claim cost of the 10% priced lowest.

![Model price against actual claim cost](results/price_vs_actual.png)

## The problem

With one flat premium, low-risk drivers pay for high-risk drivers, and the low-risk drivers may leave for a cheaper insurer. This project asks: **can a model price policies more fairly, on policies it has not seen?**

## Data

- `dataCar`: 67,856 one-year Australian vehicle policies from 2004 and 2005, used in De Jong and Heller, *Generalized Linear Models for Insurance Data*.
- The data is not stored in this repository. `get_data.py` downloads it from the R package `insuranceData`.

## Approach

1. Check the data before modelling: missing values, time insured, and claim flag against claim count.
2. Use SQL to see how far each driver age group is from one flat price.
3. Predict how often claims happen (Poisson model) and multiply by how big they are (Gamma model), allowing for part-year policies.
4. Try gradient boosting as a more complex challenger.
5. Test with five-fold cross-validation, repeated with three splits. Claim cost and claim count are never used as inputs.

## Results

| Method | Poisson deviance (lower is better) | Gini ranking score (higher is better) |
|---|---|---|
| Flat price | 0.8022 | no ranking |
| Frequency and size model (GLM) | **0.7986** | **0.113** |
| Gradient boosting | 0.7988 | 0.106 |

- The cheapest-priced 10% cost $231 a year in claims. The dearest-priced 10% cost $438.
- The youngest driver group cost 71% more than the flat price. Age group 5 cost 30% less.
- The simpler model did as well as boosting or better, so I would choose it: it is easier to explain.
- Without gender, the ranking score is 0.109 (from 0.113 on the same split), so little is lost by leaving it out.

## Limits

- Most claim cost is luck, so the improvement in deviance is small.
- The model spreads prices too far at both ends: the cheapest 10% are under-priced and the dearest 10% over-priced. A real price would need pulling back toward the average.
- The data covers one old year and is split at random, so it does not show how the model holds up over time.
- Rating factors such as age and gender need legal and fairness review before real use.

## Project files

| File | What it does |
|---|---|
| `get_data.py` | Downloads the dataset |
| `pricing.py` | Data checks, SQL view, models, cross-validation and chart |
| `results/` | Chart, age group table, price group table and summary numbers |

## Run it

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
python get_data.py
python pricing.py
```

**Tools:** Python, pandas, scikit-learn, SQL (SQLite), Matplotlib
