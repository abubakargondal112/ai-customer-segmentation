# AI Customer Segmentation & Repeat-Purchase Prediction

**Muhammad Abubakar Gondal** — M2 International Business Management, MISB Lyon

> **Which customers will buy again — and where should marketing spend go?**
> This project segments **262,751 real Amazon grocery customers** with
> K-Means and predicts repeat purchase with a Random Forest, using only
> behaviour from 2021–2022 to predict who returned in 2023.

![Repeat-purchase rate by customer segment](outputs/segment_chart.png)

---

## Key results

| Segment | Profile | Customers | Avg. purchases (2021–22) | Days since last purchase | Avg. rating | **Bought again in 2023** |
|---|---|---:|---:|---:|---:|---:|
| **3 — Loyal & recent** | Frequent, bought recently | 41,451 | 12.1 | 54 | 4.26 | **38.1%** |
| **0 — Regular, less satisfied** | Regular buyers, lower ratings | 62,891 | 4.3 | 251 | 3.23 | 19.8% |
| **2 — Happy regulars** | Regular buyers, high ratings | 73,223 | 4.3 | 278 | 4.83 | 19.5% |
| **1 — Dormant** | Few purchases, long inactive | 85,186 | 1.6 | 418 | 4.03 | 14.4% |

- Overall, **20.8%** of customers bought again in Jan–Sep 2023.
- The loyal segment is **2.6× more likely** to return than the dormant
  segment (38.1% vs 14.4%) — the clearest target for retention spend.
- Random Forest (65,688 held-out customers): **ROC-AUC 0.588**,
  PR-AUC 0.289, precision 0.331, recall 0.176. Accuracy (0.754) is
  below the majority baseline (0.792) because the model is tuned with
  balanced class weights to actually find repeat buyers instead of
  predicting "no" for everyone — for campaign targeting, ranking
  quality (AUC) matters more than raw accuracy.
- Strongest drivers: **recency** (days since last purchase), average
  gap between purchases, and tenure.

![What drives repeat purchase?](outputs/feature_importance.png)

## Marketing recommendations

- **Segment 3 (Loyal & recent, 38% return):** protect them — loyalty
  rewards, early access, subscribe-and-save offers. Cheapest revenue.
- **Segments 0 and 2 (Regulars, ~20% return):** the growth audience.
  Segment 2 already loves the products (4.83★) — cross-sell and
  reminders. Segment 0 rates lower (3.23★) — fix experience first,
  then win-back offers.
- **Segment 1 (Dormant, 14% return, inactive ~14 months):** low-cost
  email/CRM win-back only. Avoid expensive paid ads until re-engaged.

---

## Data source (real data, not simulated)

**Amazon Reviews 2023** — McAuley Lab, UC San Diego. Category:
*Grocery and Gourmet Food*, 5-core version (active customers/products
with at least 5 interactions in the full dataset). Each record is a
customer reviewing a grocery product bought on Amazon, with timestamp
and star rating. This project uses **1,382,378 interactions from
2021 to September 2023**.

- Source: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Project page: https://amazon-reviews-2023.github.io
- Citation: Hou, Y. et al. (2024). *Bridging Language and Items for
  Retrieval and Recommendation.* arXiv:2403.03952.
  https://doi.org/10.48550/arXiv.2403.03952

**Honest limitations**

- A review is a *proxy* for a purchase: customers who buy without
  reviewing are invisible, so repeat rates are lower bounds and the
  prediction task is noisy (hence the modest AUC).
- The 5-core filter keeps active customers, so results describe
  engaged grocery shoppers, not all Amazon customers.
- The rating-only file has no prices, so this is RFM-style analysis
  without the monetary (spend) dimension.

## Method

No leakage — features and label use separate time windows:

| Window | Dates | Used for |
|---|---|---|
| Observation | 1 Jan 2021 – 31 Dec 2022 | Customer features |
| Label | 1 Jan 2023 – 30 Sep 2023 | Did the customer buy again? |

Features per customer: recency, frequency, distinct products,
average rating, rating spread, tenure, average gap between purchases,
purchases in the last 3/6 months, active months.

1. **Segmentation** — K-Means, 4 segments, on log-transformed,
   standardised features (Pandas / scikit-learn).
2. **Prediction** — Random Forest (300 trees, balanced class weights)
   on the features plus segment, 75/25 stratified split.

## Tech

Python · Pandas · NumPy · scikit-learn (K-Means, Random Forest) · Matplotlib

## Run it

```bash
pip install -r requirements.txt
python src/segmentation.py
```

First run downloads the source file (~220 MB) from Hugging Face into
`data/raw/` (git-ignored; raw data is not redistributed here).
Outputs are written to `outputs/`. A walkthrough notebook is in
`notebooks/segmentation.ipynb`.

## Project structure

```
src/segmentation.py            download, features, clustering, prediction, charts
notebooks/segmentation.ipynb   notebook walkthrough
data/raw/                      source file (downloaded, git-ignored)
outputs/
  segment_chart.png            repeat rate by segment (simple bar chart)
  feature_importance.png       Random Forest feature importance
  segment_summary.csv          segment profiles
  customer_segments.csv.gz     per-customer segment + repeat label
  model_metrics.txt / .json    model performance
```
