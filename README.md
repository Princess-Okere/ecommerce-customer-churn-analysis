# Customer Churn Analysis: Who Leaves, What It Costs, and What to Watch

An exploratory analysis of 50,000 e-commerce customers in Python, built to answer a practical retention question: **who is churning, what is it costing, and which behaviours go with it?**

**Tools:** Python (pandas, NumPy, Matplotlib, Seaborn) · Jupyter Notebook
**Data:** Customer Engagement and Churn Analytics Dataset from Kaggle · 50,000 customers · 25 variables
**Scope:** Data cleaning, exploratory analysis, and seven business questions. The analysis is descriptive. It finds patterns and associations and does not include a predictive model.

---
## Project Overview

Customer churn is the loss of customers who stop buying from, or stop subscribing to, a business. For an e-commerce platform it matters because each departing customer takes future purchases with them, and keeping an existing customer is generally less costly than winning a new one. A retention team needs to know how many customers are leaving, how much value goes with them, who they are, and which behaviours go with leaving.

This project investigates those questions for a platform with 50,000 customers. I set out to measure the overall churn rate, establish how much customer value is leaving, find where churn is concentrated, and rank the behaviours that accompany it, while being clear about what the data cannot show.


## Headline findings

**28.9% of customers churned** (14,450 of 50,000).

**1. Churn hits both ends of the customer-value range.** Churned customers hold 28.6% of total lifetime value, almost exactly their 28.9% share of customers, which looks unremarkable. Splitting customers into four equal value tiers shows otherwise: churn is 41.3% in the lowest tier and 39.6% in the highest, but only 20.3% and 14.4% in the middle two. Nearly 4 in 10 of the most valuable customers have churned, and the average hid it.

![Churn rate by customer value tier](images/02_churn_rate_by_value_tier.png)

**2. Churn is concentrated in customers aged 18–24.** They churn at 48.4%, while every other age band sits between 25.5% and 26.6%. Country, tenure, and signup quarter show no meaningful differences.

**3. Churned customers engage less and meet more friction.** They log in less (9.1 times against 12.6), open fewer emails (15.9% against 22.9%), buy less often, and make more service calls (6.9 against 5.2). Churn in the lowest-engagement groups is 41.5% to 46.4%, against 18.7% to 19.9% in the highest.

**4. A buying habit matters more than discounts.** Customers with the fewest purchases churn at 45.5%, about double the rate of everyone else, and heavy discount use does not rescue them.

![Churn rate by discount usage and purchase frequency](images/05_discount_vs_purchase_frequency_heatmap.png)

**5. Friction and low engagement are the strongest signals.** Ranking 15 behaviours by how much churn differs between their lowest and highest groups, cart abandonment (34.0 points) and customer service calls (32.0) come first, followed by the engagement measures (22 to 28 points). Discount usage and returns rate are weak. Days since last purchase is a late-stage sign: churn climbs from 23.4% to 49.8% as inactivity grows, but a customer who has stopped buying may already be leaving.

![Churn-rate swing across each behaviour](images/07_behavior_signal_ranking.png)

---

## How I analysed it

`Churned` is 0 or 1, so its average for any group of customers is that group's churn rate, and one calculation serves every comparison. I judged each group against the overall rate of 28.9%, in percentage points. For behaviours, I sorted customers from lowest to highest and cut them into four equal groups, which shows how churn changes across the range of a behaviour instead of comparing only averages.

---

## Data cleaning: what I found and what I decided

- **Impossible values.** Summary statistics exposed ages of 5, 10, 150, and 200 (50 customers), 40 negative purchase counts, and 237 percentage values above 100 (cart abandonment and discount usage).
- **Cells, not rows.** Only 326 rows (0.65%) had a problem, and just one had two. I set only the invalid cells to missing, on a working copy, instead of deleting rows or inventing replacements. All 50,000 customers stayed in the analysis.
- **Existing missing values left as they are.** Fourteen columns have gaps of up to 12%. I reported how many customers sit behind every result. A check showed that customers with a missing session duration or email open rate churned at about 41% against 28% for the rest, so those gaps are not random.
- **Fractional purchase counts.** 11,241 rows (22.5%) hold non-whole purchase counts. I flagged them and left them unchanged.

---

## What a retention team could consider

These are suggestions drawn from the patterns above. None has been tested.

- Look separately at the high-value tier, where churn is almost as high as in the lowest tier.
- Examine what is different about 18–24 customers before acting on the age finding (see the limitations).
- Help low-frequency customers reach a regular buying pattern, rather than relying on discounts.
- Investigate checkout abandonment and customers who contact support repeatedly.
- Consider win-back messages around 30 and 60 days without a purchase.

---

## Limitations

- **The data is a snapshot with no dates.** It shows that churned customers *have* lower engagement, not that their engagement fell before they left.
- **The findings are associations, not proof of cause.** No significance tests were run.
- **The age finding needs checking.** Age 18 alone holds 2,639 customers, about 40% of the 18–24 group, which could mean the youngest customers are recorded at the minimum age. Churn at age 18 should be compared with ages 19–24.
- **Variable definitions are undocumented.** The currency and period of lifetime value, and the churn time window, are not stated.
- **Scope.** Two further business questions (which customers to save first, and the size of the opportunity) are not yet answered.

---

## Repository

- `Ecom_project.ipynb`: the full analysis (cleaning, exploration, seven business questions)
- `Detailed_Report.md`: the full write-up, with the reasoning behind each step and each result
- `images/`: charts used in the write-ups

<!-- CONFIRM: use your actual notebook file name. -->

To run the notebook, install `pandas`, `numpy`, `matplotlib`, and `seaborn`, place `eCommerce-dataset.csv` in the same folder, and run the cells from top to bottom.
