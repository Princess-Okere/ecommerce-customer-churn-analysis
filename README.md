# Ecommerce customer churn analysis
Exploratory data analysis of 50,000 e-commerce customer records using Python to investigate customer churn patterns, engagement, purchasing behavior, and potential customer retention opportunities.

# Customer Churn Analysis:

**Tools:** Python · pandas · NumPy · Matplotlib · Seaborn · Jupyter Notebook

**Dataset:** Ecommerce Customer Behavior Dataset (Kaggle) · 50,000 customers · 25 variables

**Scope:** Data cleaning, exploratory data analysis, visualization, and seven business questions about customer churn

> **How to read this report.** Throughout the report I separate three kinds of statement:
> **Finding** (what the data shows, with figures taken from the notebook), **Interpretation** (what I think the finding means), and **Recommendation** (what the business could consider).
> The analysis is exploratory and descriptive. It identifies patterns and associations in a one-time snapshot of customers. It does not establish cause and effect, and it does not include a predictive model.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Data Understanding](#2-data-understanding)
3. [Data Cleaning and Preprocessing](#3-data-cleaning-and-preprocessing)
4. [Exploratory Data Analysis: Approach and Techniques](#4-exploratory-data-analysis-approach-and-techniques)
5. [Data Visualization](#5-data-visualization)
6. [Business Questions, Findings, and Insights](#6-business-questions-findings-and-insights)
7. [Overall Findings and Business Implications](#7-overall-findings-and-business-implications)
8. [Limitations and Areas for Further Investigation](#8-limitations-and-areas-for-further-investigation)
9. [Conclusion](#9-conclusion)

---

## 1. Project Overview

### 1.1 The business problem

Customer churn is the loss of customers who stop buying from, or stop subscribing to, a business. For an e-commerce platform it matters because every customer who leaves takes future purchases with them, and retaining an existing customer is generally less costly than acquiring a new one. A retention team therefore needs answers to a practical set of questions: how many customers are leaving, how much value goes with them, who they are, what they do differently before they go, and which of those behaviours could serve as warning signs.

This project investigates those questions for a platform with 50,000 customers. Each row of the dataset is one customer, described by demographic, behavioural, transactional, and financial variables, and each customer is labelled as churned or retained.

### 1.2 Objectives

I set out to:

- Measure the overall churn rate and describe how churned customers differ from retained customers.
- Establish how much customer value is leaving, and whether the business is losing its most valuable or its least valuable customers.
- Find where churn is concentrated across country, age, tenure, and signup quarter.
- Examine which engagement, friction, and purchasing behaviours accompany churn, and rank them as potential warning signals.
- Turn the technical results into findings a retention or marketing team could act on, while being clear about what the data cannot show.

### 1.3 Business questions

The notebook opens with seven business questions which I answered in the notebook.

| # | Business question | Status |
|---|---|---|
| Q1 | What is our churn rate, and how do churned customers differ from retained ones? | Answered |
| Q2 | How much value is leaving with churned customers, and are we losing our best customers or our least valuable ones? | Answered |
| Q3 | Where is churn concentrated: by country, age group, tenure, or signup quarter? | Answered |
| Q4 | Do churned customers disengage before they leave? | Answered (see the note on timing in Q4) |
| Q5 | Is dissatisfaction driving churn: service calls, returns, and cart abandonment? | Answered (as an association) |
| Q6 | Does purchase behaviour and discount dependence signal churn risk? | Answered |
| Q7 | Which behaviours are the strongest early-warning signals of churn? | Answered |

### 1.4 Scope and approach

The work follows a deliberate order: inspect and clean the data, establish the baseline churn rate, measure what churn costs in value, locate it across customer segments, and then examine behaviour. Each stage uses the previous one. The data is a snapshot with no transaction dates, so the analysis compares groups of customers. It cannot follow an individual customer over time.

---

## 2. Data Understanding

### 2.1 Source and structure

The data was loaded from `eCommerce-dataset.csv`. It has **50,000 rows and 25 columns**. Each row is a single customer. There is no customer identifier column. Of the 25 columns, 19 are stored as decimal numbers (`float64`), 2 as integers (`Login_Frequency` and `Churned`), and 4 as text (`Gender`, `Country`, `City`, `Signup_Quarter`).

The dataset arrived without a data dictionary, so the meaning of each variable below is interpreted from its name and its range of values.


### 2.2 Variables

I grouped the variables by what they describe. The notebook uses the same five groupings when presenting the churned-versus-retained profile (Q1).

| Group | Variable | Type | Missing values (original data) |
|---|---|---|---|
| **Customer profile and lifecycle** | Age | float | 2,495 |
| | Gender | text | 0 |
| | Country | text | 0 |
| | City | text | 0 |
| | Membership_Years | float | 0 |
| | Signup_Quarter | text | 0 |
| **Engagement and interaction** | Login_Frequency | integer | 0 |
| | Session_Duration_Avg | float | 3,399 |
| | Pages_Per_Session | float | 3,000 |
| | Wishlist_Items | float | 4,000 |
| | Email_Open_Rate | float | 2,528 |
| | Product_Reviews_Written | float | 3,500 |
| | Social_Media_Engagement_Score | float | 6,000 |
| | Mobile_App_Usage | float | 5,000 |
| **Purchasing behaviour** | Total_Purchases | float | 0 |
| | Average_Order_Value | float | 0 |
| | Days_Since_Last_Purchase | float | 3,000 |
| | Cart_Abandonment_Rate | float | 0 |
| | Discount_Usage_Rate | float | 3,500 |
| **Customer experience** | Customer_Service_Calls | float | 168 |
| | Returns_Rate | float | 4,491 |
| **Financial behaviour** | Payment_Method_Diversity | float | 2,500 |
| | Lifetime_Value | float | 0 |
| | Credit_Balance | float | 5,500 |
| **Outcome** | Churned (0 = retained, 1 = churned) | integer | 0 |

Several count-type columns are stored as decimals. This is a side effect of missing values: pandas stores a missing value as a floating-point `NaN`, so a column containing even one missing value is converted from integer to float. I noted this in the notebook when I inspected `Age`.

### 2.3 Why this data suits the problem

The dataset covers the three things a retention analysis needs: an outcome (`Churned`), a measure of customer worth (`Lifetime_Value`), and a wide set of behavioural signals (engagement, purchasing, friction, and financial variables). Because the outcome is a binary label, every behavioural variable can be compared between churned and retained customers, and the churn rate can be calculated for any group of customers.

### 2.4 First look at the outcome

Of the 50,000 customers, **35,550 were retained (71.1%)** and **14,450 churned (28.9%)**. The outcome is moderately imbalanced rather than extremely so.

### 2.5 What the first inspection revealed

I began with `df.shape`, `df.head()`, `df.info()`, a transposed `df.describe()`, and a count of missing values per column. The `describe()` output, and in particular the minimum and maximum of each column, exposed the data quality problems documented in Section 3: an age range of 5 to 200, a purchase count as low as −13 with a maximum of 128.7, and two rate columns that exceed 100. The rate variables (cart abandonment, discount usage, returns, email open rate) are expressed on a 0–100 scale, judging by their typical values.

<!-- CONFIRM: The 0-100 scale for rates is my reading of the describe() output (typical values 40-60), not something you wrote in the notebook. -->

---

## 3. Data Cleaning and Preprocessing

### 3.1 Summary of operations

| # | Operation | Problem addressed | Outcome |
|---|---|---|---|
| 1 | Quality inspection (shape, types, summary statistics, null counts) | Unknown condition of the data | Identified impossible values and missing values |
| 2 | Duplicate check | Customers counted twice | 0 duplicate rows |
| 3 | Category consistency check (Gender, Country) | Spelling variants splitting one category | None found |
| 4 | Investigation of invalid values (Age, Total_Purchases, rate columns) | Values that cannot be real | 327 invalid cells identified across four columns |
| 5 | Cross-column consistency check (purchases, order value, lifetime value) | Deciding which field is faulty | Purchase count identified as the faulty field in negative rows |
| 6 | Problems-per-row check | Deciding between cell-level and row-level treatment | 326 rows affected; only 1 row had two problems |
| 7 | Working copy and cell-level blanking | Invalid values distorting averages and charts | Invalid cells set to missing; all 50,000 rows retained |
| 8 | Missing-value review | Gaps in 14 columns | Left as missing; non-null counts reported with results |
| 9 | Missingness-versus-churn check | Whether the gaps are linked to churn | Some gaps are linked to churn (see 3.8) |
| 10 | Derived columns and reusable functions | Preparing the data for segment comparisons | Five derived columns; four helper functions |

I kept the original data frame untouched (`df`) and did all cleaning on a copy (`df_clean`). This means the raw data stays available for checking any decision.

### 3.2 Quality inspection

**What I did:** I checked the dimensions, the first rows, the data types and non-null counts (`df.info()`), the summary statistics of every numeric column (`df.describe().T`), and the number of missing values in each column.

**Why:** Summary statistics are the quickest way to find values that cannot be real. A column's minimum and maximum, compared with its quartiles, shows immediately whether extreme values are isolated or part of the normal range.

**Outcome:** The minimum and maximum values flagged four problem areas, described in 3.4. The null count showed 14 of the 25 columns contain missing values, covered in 3.8.

### 3.3 Duplicates and category consistency

**Duplicates.** `df.duplicated().sum()` returned **0**. Duplicate rows would have counted some customers twice and distorted every rate. Because the dataset has no customer ID, this check only catches rows that are identical in all 25 columns, which is the most that can be tested.

**Category consistency.** I listed the unique values of `Gender` (Male, Female, Other) and `Country` (France, UK, Canada, USA, India, Japan, Germany, Australia), specifically to look for spelling variants that would split one category into two, such as "USA" and "usa". There were none. `Signup_Quarter` appears later in the analysis with four clean values (Q1 to Q4). The notebook does not include a separate unique-value check for `City`.

### 3.4 Invalid values: investigation and rules

I investigated each suspicious column by counting the affected rows and looking at the actual values, instead of applying a blanket rule.

<!-- CONFIRM: The reasoning for each rule below is partly recorded in the notebook (the observation notes) and partly my reconstruction. Please check it matches your thinking. -->

| Column | Problem | Rows affected | Rule applied |
|---|---|---|---|
| **Age** | Minimum 5, maximum 200 | 30 below 18 (age 5: 16 rows; age 10: 14 rows); 20 above 100 (age 150: 9 rows; age 200: 11 rows) | Age below 18 or above 100 is invalid |
| **Total_Purchases** | Negative counts (minimum −13) | 40 | Negative values are invalid |
| **Cart_Abandonment_Rate** | Maximum 143.74 on a 0–100 scale | 30 above 100 | Values above 100 are invalid |
| **Discount_Usage_Rate** | Maximum 116.64 on a 0–100 scale | 207 above 100 | Values above 100 are invalid |

**Age:** Customers below the age of 18 may not necessarily be invalid records, as minors can access online shopping platforms through parent- or guardian-managed accounts. However, extremely young ages (e.g., 5 or 10) warrant further investigation to determine whether they represent legitimate customer information, shared accounts, or data-entry errors, and an age of 150 or 200 is impossible. I recorded in the notebook that any age under 18 should be investigated. The value counts show why a cut-off at 18 is a reasonable boundary: the valid ages form a continuous range from 18 to 75, and there are no customers aged 11 to 17. The values 5, 10, 150, and 200 are isolated and sit outside that range.

**Total_Purchases:** This column counts purchases, so it should be neither negative nor fractional. I found 40 negative values and 11,241 values that are not whole numbers. I treated these two problems differently (see 3.7).

**Rate columns:** Cart abandonment, discount usage, returns, email open rate, and social media engagement are all percentages on a 0–100 scale. I tested all five for values above 100 or below 0. Only cart abandonment (30 rows) and discount usage (207 rows) exceeded 100. None had negative values.


### 3.5 Cross-column consistency check

For the negative `Total_Purchases` rows I looked at the other two money-related columns. Those rows still had positive values for `Average_Order_Value` and `Lifetime_Value`. For example, a row with −9.1 purchases had an average order value of 285.01 and a lifetime value of 4,885.17. In contrast, every row with `Total_Purchases` equal to zero had a `Lifetime_Value` of zero, which is consistent. There are nine such rows, and each still carries an average order value.

**Interpretation.** A customer with a positive lifetime value must have bought something, so for the negative rows the purchase count looks like the faulty field, not the order value or lifetime value. This supports blanking only the faulty cell and keeping the rest of the row.

### 3.6 Cell-level versus row-level treatment

Before choosing a treatment I counted how many rows had more than one problem.

| Problems in a row | Rows |
|---|---|
| 0 | 49,674 |
| 1 | 325 |
| 2 | 1 |

Only 326 rows (0.65% of the data) had any problem, and a single row had two. The damage was therefore isolated and spread thinly across columns, not concentrated in a block of corrupted records.

**Decision:** I set only the invalid cell to missing and kept the rest of the row. Deleting the 326 rows would have thrown away valid information in the other 24 columns. Replacing a bad age with the median, or capping a rate at 100, would have created a number that nobody recorded. Setting the value to missing is the most conservative option, and it matches how I handled the missing values already in the data (3.8).

**Outcome:** After the change, the checks confirmed that the values were sensible and that no rows were lost:

| Column | Non-null count after cleaning | Range after cleaning |
|---|---|---|
| Age | 47,455 | 18 to 75 |
| Total_Purchases | 49,960 | 0 to 128.7 |
| Cart_Abandonment_Rate | 49,970 | 0 to 100.00 |
| Discount_Usage_Rate | 46,293 | 0.24 to 99.96 |

The data frame still had 50,000 rows. Missing ages rose from 2,495 to 2,545, missing purchase counts from 0 to 40, missing cart abandonment values from 0 to 30, and missing discount values from 3,500 to 3,707.

### 3.7 Non-whole purchase counts (identified, not altered)

I identified 11,241 `Total_Purchases` values (22.5% of rows) that are not whole numbers, but I did not change them. Unlike the 40 negative values, the fractional values are far too widespread to be treated as isolated entry errors, and blanking them would have removed nearly a quarter of a core variable. They remain as recorded and are listed as a limitation in Section 8.


### 3.8 Missing values

**Inventory.** Fourteen columns contain missing values, ranging from 0.3% (`Customer_Service_Calls`, 168 rows) to 12.0% (`Social_Media_Engagement_Score`, 6,000 rows). The largest gaps are in the engagement and financial columns.

| Column | Missing (original) | Share of rows |
|---|---|---|
| Social_Media_Engagement_Score | 6,000 | 12.0% |
| Credit_Balance | 5,500 | 11.0% |
| Mobile_App_Usage | 5,000 | 10.0% |
| Returns_Rate | 4,491 | 9.0% |
| Wishlist_Items | 4,000 | 8.0% |
| Discount_Usage_Rate | 3,500 | 7.0% |
| Product_Reviews_Written | 3,500 | 7.0% |
| Session_Duration_Avg | 3,399 | 6.8% |
| Pages_Per_Session | 3,000 | 6.0% |
| Days_Since_Last_Purchase | 3,000 | 6.0% |
| Email_Open_Rate | 2,528 | 5.1% |
| Payment_Method_Diversity | 2,500 | 5.0% |
| Age | 2,495 | 5.0% |
| Customer_Service_Calls | 168 | 0.3% |

**Decision:** I did not fill or delete any missing values. The notebook contains no imputation and no row removal for the existing gaps. Every analysis uses the customers who have a recorded value for the variable in question, and I report the number of customers behind each average (the `N_Retained` and `N_Churned` columns in the Q1 profile).

**Why:** The work in this project is exploratory, and pandas skips missing values when it calculates means, counts, and group summaries, so the analysis runs correctly without filling them. Filling blanks with zero would have been wrong, because several of these columns also contain genuine zeros, which means a blank and a zero are different things. Deleting every row with a gap would have removed a large share of the customers, because the gaps are spread across 14 columns.


### 3.9 Are the gaps linked to churn?

Leaving values missing is only safe if the missing customers are not systematically different from the rest. I tested this by comparing the churn rate of customers with a missing value against those with a recorded value, first for `Age` and then for every column with gaps.

| Column | Customers missing | Churn when missing | Churn when present | Gap (points) |
|---|---|---|---|---|
| Session_Duration_Avg | 3,399 | 41.1% | 28.0% | **+13.1** |
| Email_Open_Rate | 2,528 | 40.7% | 28.3% | **+12.4** |
| Customer_Service_Calls | 168 | 35.7% | 28.9% | +6.8 |
| Product_Reviews_Written | 3,500 | 30.0% | 28.8% | +1.2 |
| Returns_Rate | 4,491 | 29.9% | 28.8% | +1.1 |
| Social_Media_Engagement_Score | 6,000 | 29.7% | 28.8% | +0.9 |
| Credit_Balance | 5,500 | 29.5% | 28.8% | +0.7 |
| Days_Since_Last_Purchase | 3,000 | 29.5% | 28.9% | +0.6 |
| Wishlist_Items | 4,000 | 29.0% | 28.9% | +0.1 |
| Mobile_App_Usage | 5,000 | 28.7% | 28.9% | −0.2 |
| Pages_Per_Session | 3,000 | 27.9% | 29.0% | −1.1 |
| Payment_Method_Diversity | 2,500 | 27.9% | 29.0% | −1.1 |
| Discount_Usage_Rate | 3,500 | 26.3% | 29.1% | −2.8 |
| Age | 2,495 | 25.3% | 29.1% | −3.8 |


**Finding:** For most columns the churn rate of the missing group is within about 3 points of the rest. Two columns stand out: customers with a missing `Session_Duration_Avg` or `Email_Open_Rate` churned at about 41%, compared with about 28% for those with a recorded value. Missing `Customer_Service_Calls` is also higher (35.7%), though it covers only 168 customers.

**Interpretation.** Missingness is not random in every column. In at least two engagement columns, customers with no recorded value are more likely to have churned. The consequence is that the analyses of `Session_Duration_Avg` and `Email_Open_Rate` leave out a group that behaves differently, and I treat this as a limitation (Section 8). The notebook shows this table without a written interpretation, so the reading above is mine.

### 3.10 Derived columns

I created these columns on the working copy to make the segment comparisons possible. Each keeps the original column intact.

| New column | Built from | Method | Purpose |
|---|---|---|---|
| `Churn_status` | `Churned` | Mapped 0 to "Retained" and 1 to "Churned" | Readable labels in tables and charts |
| `LTV_Tier` | `Lifetime_Value` | Split into four equal-sized groups (quartiles): Low, Mid-Low, Mid-High, High (12,500 customers each) | Compare churn across customer value levels (Q2) |
| `Age_Band` | `Age` | Fixed ranges: 18–24, 25–34, 35–44, 45–54, 55–64, 65+ | Compare churn by age group (Q3) |
| `Tenure_Band` | `Membership_Years` | Fixed ranges: under 1 year, 1–2, 2–3, 3–5, 5+ years | Compare churn by length of membership (Q3) |
| `Recency_Band` | `Days_Since_Last_Purchase` | Fixed ranges: 0–14, 15–29, 30–59, 60–89, 90+ days | Show how churn changes with inactivity (Q6) |

**Why two different banding methods:** For customer value I used equal-sized quartile groups (`pd.qcut`). As I documented in the notebook, this ranks customers by lifetime value and splits them at the 25th, 50th, and 75th percentiles, so each tier holds the same share of the customer base and the churn rates are directly comparable. For age, tenure, and recency I used fixed ranges (`pd.cut`), because those ranges carry business meaning ("under 25", "less than a year", "90 or more days inactive"), which a quartile boundary does not.

<!-- CONFIRM: The notebook explains the quartile method for LTV_Tier. The choice of the specific age, tenure, and recency boundaries is not explained in the notebook; the reasoning above is my reconstruction. -->

The widest band, "90+ days", is open-ended. The data ends at 287 days, and the upper edge of 400 in the code is only a ceiling. The last band holds 2,313 customers, so splitting it further would have produced small groups.

### 3.11 Reusable functions

To keep every comparison consistent, I wrote four helper functions once and reused them.

| Function | What it does | Used in |
|---|---|---|
| `churn_summary(data, column)` | Groups customers by a column and returns the number of customers, the number who churned, the churn rate, and the gap from the overall churn rate in percentage points | Q3, recency in Q6 |
| `ladder(data, columns)` | For each behaviour column, splits customers into four equal groups from lowest to highest and returns the churn rate of each group plus the gap between the highest and lowest group | Q4, Q5, Q6, Q7 |
| `plot_ladder(table, title)` | Draws a labelled heat map of a ladder table | Q4, Q5 |
| `plot_churn(summary, title, xlabel)` | Draws a labelled bar chart of churn rate with a reference line at the overall rate | Recency chart |

Using one function for all groups guarantees that the churn rate and the gap are calculated the same way everywhere, and it avoids repeating the same code for each variable.

---

## 4. Exploratory Data Analysis: Approach and Techniques

The exploratory analysis moves from broad to specific. It starts with the overall churn rate, then asks what churn costs, then where it concentrates, and finally which behaviours accompany it. This section explains each technique and why it suited the question. The full results and their business meaning are in [Section 6](#6-business-questions-findings-and-insights), where each analysis is presented under its business question.

**Two ideas underpin most of the analysis:**

- **Churn rate as an average.** `Churned` holds 0 for retained customers and 1 for churned ones. The average of this column for any group of customers is therefore that group's churn rate. This lets one calculation serve every comparison: churn by country, by age band, by value tier, and so on.
- **The gap, in percentage points.** To judge whether a group's churn rate is unusual, I compare it with something: the overall rate of 28.9%, or another group. The difference between two percentages is expressed in percentage points. For example, 48.4% against 28.9% is a gap of 19.5 points.


### 4.1 Baseline churn measurement

- **Objective:** Establish how many customers churned and what share of the base that is.
- **Technique:** Counts and percentages of each churn status, and the average of the 0/1 `Churned` column.
- **Why it was useful:** The overall rate is the yardstick for every later comparison. A group's rate only means something relative to it.
- **Key finding:** 14,450 of 50,000 customers churned: a churn rate of 28.9%.

### 4.2 Profile comparison of group averages

- **Objective:** See how churned and retained customers differ across every numeric variable.
- **Technique:** I grouped customers by churn status, calculated the average of each numeric variable, and put the two groups side by side, one row per variable. For each variable I added the difference, the difference as a percentage of the retained average, and the number of customers with a recorded value in each group. I then grouped the 20 rows into five themes (demographics and membership, engagement, purchasing, customer experience, financial) so the table can be read at a glance.
- **Why it was useful:** It works as a screening step. It scans all the variables at once and shows which differ most, so the deeper analyses in Q4 to Q7 can focus on the variables that matter. The counts matter because variables have different numbers of missing values.
- **Key findings:** Churned customers average lower engagement, fewer purchases, longer inactivity, and more friction signals, but a higher average order value. Membership years and payment method diversity show no difference. Lifetime value is nearly the same (1,425.42 against 1,446.81).
- **Interpretation:** Averages show that the groups differ, not how the risk changes across the range of a behaviour. That is the gap the later quartile-based techniques fill.

### 4.3 Value concentration and value tiers

- **Objective:** Measure the lifetime value held by churned customers, and find out whether churn falls on high-value or low-value customers.
- **Technique:** First, total and average lifetime value for each churn group and the churned group's share of total value, compared with its share of customers. Second, customers split into four equal-sized value tiers, with the churn rate calculated within each.
- **Why it was useful:** The first step gives the headline cost. The second step is the more important one: the average hid a pattern that the tiers revealed.
- **Key finding:** Churned customers hold 28.6% of lifetime value while being 28.9% of customers, but churn follows a U-shape across value tiers (41.3%, 20.3%, 14.4%, 39.6%).
- **Interpretation:** Similar averages can hide very different distributions. Here the two extremes of the value range churn heavily and the middle holds on, so the average looks unremarkable.

### 4.4 Segment comparison by category or band

- **Objective:** Find where churn concentrates among countries, age groups, tenure groups, and signup quarters.
- **Technique:** One function (`churn_summary`) produces, for any grouping, the number of customers, the number who churned, the churn rate, and the gap from the overall rate. I then summarised each dimension by the spread between its highest and lowest churn rate, to rank the four dimensions.
- **Why it was useful:** Showing the customer count next to each rate guards against reading too much into small groups. The spread ranks four different dimensions on one scale: how differently churn behaves across the groups of each.
- **Key finding:** Age separates churn far more than anything else (spread 22.9 points), and the effect sits in one group: customers aged 18–24 churn at 48.4%. Country (2.6), signup quarter (1.5), and tenure (1.0) are close to flat.

### 4.5 Quartile-band comparison (the "ladder")

- **Objective:** For each behaviour, show how the churn rate changes as the behaviour goes from low to high.
- **Technique:** For each behaviour, customers with a recorded value are ranked and split into four equal groups (Low, Mid-Low, Mid-High, High), and the churn rate is calculated in each. The difference between the High and Low groups is the "gap" for that behaviour. I call the resulting table a ladder.
- **Why it was useful:**
- The gap is measured in churn-rate points for every behaviour, so behaviours with different units (logins per month, a percentage, a count of calls) can be compared on one scale.
  - It shows the shape of the relationship, not just its direction: a steady slope, a sudden jump, or a flat line.
  - Because customers are ranked and grouped, a few extreme values cannot dominate the result.
- **Key findings:** All eight engagement behaviours show lower churn at higher engagement. Of the friction behaviours, cart abandonment and service calls show large gaps, and returns show a small one. Purchase frequency shows a sharp drop after the lowest group.

### 4.6 Two-way grid

- **Objective:** Test whether discount usage matters once purchase frequency is taken into account, and vice versa.
- **Technique:** A pivot table with discount usage group in the rows, purchase frequency group in the columns, and the churn rate in each of the 16 cells, with a second grid of customer counts.
- **Why it was useful:** A single ladder cannot say whether a discount effect is real or simply reflects how often customers buy. The grid compares customers who buy equally often but use discounts differently, and the other way round. The count grid shows whether each cell holds enough customers to trust.
- **Key finding:** Purchase frequency is the stronger factor. Discount usage has a smaller, secondary association.

### 4.7 Recency bands

- **Objective:** See how churn changes with the time since a customer last bought.
- **Technique:** Fixed day ranges chosen to be meaningful to a business (under 15 days, 15–29, 30–59, 60–89, 90 or more), with the churn rate and customer count for each.
- **Why it was useful:** Recency windows can be turned into trigger points for action, such as when to send a win-back message. The window shows where churn rises above the company average.
- **Key finding:** Churn rises with every step and accelerates, from 23.4% for 0–14 days to 49.8% for 90 or more days.

### 4.8 Signal ranking with correlation

- **Objective:** Rank all behaviours by how strongly they separate churners.
- **Technique:** For each of 15 behaviours, I took the range of the four ladder groups (highest churn rate minus lowest), noted which group was riskiest and safest, and calculated the correlation between the behaviour and `Churned`.
- **Why it was useful:** The range captures any pattern, including jumps and U-shapes. The correlation measures how consistently the two move together in a straight line. Reading both side by side shows where a straight-line measure understates a real relationship.
- **Key finding:** Cart abandonment and customer service calls rank highest; discount usage and returns rate rank lowest.

---

## 5. Data Visualization

The notebook contains seven charts. Where a result is a ranking or a pattern across many groups, I used a chart. Where the reader needs exact figures for many items (the Q1 profile and the Q3 segment tables), I used tables.

Across all charts I made the same design choices. Values are printed on the bars and in the heat map cells, so the y-axis tick values are removed to reduce clutter. Churn rates are compared against the overall rate of 28.9% wherever a reference line makes sense. Group labels (Low, Mid-Low, Mid-High, High) are consistent across charts, and each chart has a descriptive title.

| # | Chart | Type | Question | File |
|---|---|---|---|---|
| 1 | Customers by churn status | Bar chart (count) | Q1 | `images/01_customers_by_churn_status.png` |
| 2 | Churn rate by customer value tier | Bar chart with reference line | Q2 | `images/02_churn_rate_by_value_tier.png` |
| 3 | Churn rate by engagement level | Annotated heat map | Q4 | `images/03_engagement_ladder_heatmap.png` |
| 4 | Churn rate by friction level | Annotated heat map | Q5 | `images/04_friction_ladder_heatmap.png` |
| 5 | Discount usage vs purchase frequency | Annotated heat map (4 × 4 grid) | Q6 | `images/05_discount_vs_purchase_frequency_heatmap.png` |
| 6 | Churn rate by days since last purchase | Bar chart with reference line | Q6 | `images/06_churn_rate_by_recency.png` |
| 7 | Churn-rate swing across each behaviour | Horizontal bar chart (ranked) | Q7 | `images/07_behavior_signal_ranking.png` |

### Chart 1: Customers by churn status

![Customers by churn status](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/4e2afaf55647d632cd09a2de15729e8950b09ee9/01_customers_by_churn_status.png)

- **Chart and purpose:** A bar chart of the number of retained and churned customers, to show the scale of the problem and the imbalance in the outcome.
- **Why this chart:** With two categories, a bar chart with the counts printed on the bars is the simplest honest display. The y-axis ticks are removed because the labels carry the values.
- **What it show:** 35,550 retained customers against 14,450 churned. Retained customers outnumber churned ones by roughly 2.5 to 1.
- **Business insight:** Churn is a substantial minority, not a rare event.

### Chart 2: Churn rate by customer value tier

![Churn rate by customer value tier](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/4e2afaf55647d632cd09a2de15729e8950b09ee9/02_churn_rate_by_value_tier.png)

- **Chart and purpose:** A bar chart of the churn rate in each of the four value tiers, with a dashed line at the overall churn rate.
- **Why this chart:** The tiers are an ordered scale, and bars let the eye compare their heights directly. The dashed benchmark shows immediately which tiers are above or below the company average, which is more informative than reading four numbers.
- **What it shows:** A U-shape: the Low (41.3%) and High (39.6%) tiers sit well above the line, and the Mid-Low (20.3%) and Mid-High (14.4%) tiers sit well below it.
- **Business insight:** Churn is not only a low-value problem. The business is losing customers at both ends of the value range, and nearly 4 in 10 of the highest-value tier have churned.

### Chart 3: Churn rate by engagement level

![Churn rate by engagement level](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/4e2afaf55647d632cd09a2de15729e8950b09ee9/03_engagement_ladder_heatmap.png)

- **Chart and purpose:** A heat map with eight engagement behaviours in rows and the four groups (lowest to highest 25%) in columns. Each cell holds a churn rate.
- **Why this chart:** Eight behaviours across four groups is 32 values. A heat map lets the reader see the overall pattern at once through colour intensity, while the printed numbers keep the exact values available. Rows are sorted by the size of the gap, so the strongest signals appear at the top.
- **What it shows:** The darkest cells are all in the Low column (41.5% to 46.4%), and the lightest in the High column (18.7% to 19.9%). The largest fall in churn happens between Low and Mid-Low.
- **Business insight:** Low engagement goes with high churn consistently across every channel measured. Because the eight behaviours are related, they tell one story, not eight.

### Chart 4: Churn rate by friction level

![Churn rate by friction level](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/381e93b0fca2efd1fa6140f69c7573f979a539ae/04_friction_ladder_heatmap.png)

- **Chart and purpose:** The same heat map design for the three friction behaviours: cart abandonment, customer service calls, and returns rate.
- **Why this chart:** Reusing the design lets the reader compare the engagement and friction results directly.
- **What it shows:** Cart abandonment stays at 18.6% to 24.7% until the highest group, where it jumps to 52.6%. Customer service calls rise from 13.8% and 18.2% in the lower two groups to 40.1% and 45.8% in the upper two. Returns rate rises gradually from 25.5% to 33.5%.
- **Business insight:** The relationship with churn is strongest at the high end of cart abandonment and from the Mid-High group upward for service calls. Returns is the weakest of the three.

### Chart 5: Discount usage versus purchase frequency

![Discount usage vs purchase frequency](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/381e93b0fca2efd1fa6140f69c7573f979a539ae/05_discount_vs_purchase_frequency_heatmap.png)

- **Chart and purpose:** A 4 × 4 heat map showing the churn rate for every combination of discount usage group and purchase frequency group.
- **Why this chart:** It answers a two-variable question that a single bar chart cannot: whether discounts matter for customers who buy equally often.
- **What it shows:** The left column (lowest purchase frequency) is darkest in every row, at 41.8% to 49.0%. Beyond that column, churn drops sharply and stays level. Within the three higher-frequency columns, the lowest-discount row (about 30% to 31%) is clearly higher than the highest-discount row (about 19.5%).
- **Business insight:** Building a regular buying habit is the larger lever. Discounts alone do not rescue customers who buy rarely.

### Chart 6: Churn rate by days since last purchase

![Churn rate by days since last purchase](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/381e93b0fca2efd1fa6140f69c7573f979a539ae/06_churn_rate_by_recency.png)

- **Chart and purpose:** A bar chart of churn rate across five inactivity windows, with the overall churn rate as a dashed line.
- **Why this chart:** The windows are ordered in time, so a bar chart shows the progression, and the reference line shows when risk crosses the company average.
- **What it shows:** A staircase from 23.4% to 49.8%. The steps get larger as inactivity grows, and the bars cross the overall rate at the 30–59 day window.
- **Business insight:** The pattern suggests natural moments for win-back messages, around 30 and 60 days without a purchase. It is a late-stage sign, because customers who have stopped buying may already be leaving.

### Chart 7: Churn-rate swing across each behaviour

![Churn-rate swing across each behaviour](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/381e93b0fca2efd1fa6140f69c7573f979a539ae/07%20behavior%20signal%20ranking..png)

- **Chart and purpose:** A ranked horizontal bar chart of the churn-rate gap for each of the 15 behaviours.
- **Why this chart:** A ranking is best read as a sorted bar chart, and horizontal bars give the long variable names room.
- **What it shows:** Cart abandonment (34.0) and customer service calls (32.0) lead, followed by the engagement behaviours (22.0 to 27.6) and purchase frequency (22.5). Discount usage (9.8) and returns rate (8.0) are at the bottom.
- **Business insight:** If a team can only watch a few signals, friction and engagement signals separate churners best.

---

## 6. Business Questions, Findings, and Insights

Each question below follows the same structure: why it matters, the approach, the results, what they mean, the key insight, and the implications for retention. Method details are in [Section 4](#4-exploratory-data-analysis-approach-and-techniques), and the charts are in [Section 5](#5-data-visualization).

---

### Q1. What is our churn rate, and how do churned customers differ from retained ones?

**Why it matters.** The churn rate is the first thing a retention team needs to know, because it sets the size of the problem. The comparison of churned and retained customers is a screening step: it shows which characteristics differ, so the deeper analyses can focus there.

**Approach.** I counted customers in each churn group, converted the counts to percentages, and confirmed the churn rate as the average of the 0/1 `Churned` column. I then compared the average of every numeric variable between the two groups (technique 4.2), reporting the number of customers with a recorded value behind each average.

**Results: churn rate.**

| Churn status | Customers | Share |
|---|---|---|
| Retained | 35,550 | 71.1% |
| Churned | 14,450 | 28.9% |

The overall churn rate is **28.9%** (14,450 customers out of 50,000).

**Results: churned versus retained profile.** Averages were calculated after the invalid values had been set to missing. `N` columns show how many customers had a recorded value.

| Theme | Variable | Retained | Churned | Difference | % difference | N retained | N churned |
|---|---|---|---|---|---|---|---|
| **Demographics and membership** | Age | 38.53 | 35.90 | −2.63 | −6.83% | 33,657 | 13,798 |
| | Membership_Years | 2.98 | 2.98 | −0.00 | −0.09% | 35,550 | 14,450 |
| **Engagement and interaction** | Login_Frequency | 12.64 | 9.12 | −3.52 | −27.86% | 35,550 | 14,450 |
| | Session_Duration_Avg | 29.21 | 23.69 | −5.52 | −18.90% | 33,549 | 13,052 |
| | Pages_Per_Session | 9.30 | 7.37 | −1.93 | −20.77% | 33,388 | 13,612 |
| | Wishlist_Items | 4.70 | 3.31 | −1.39 | −29.60% | 32,708 | 13,292 |
| | Email_Open_Rate | 22.93 | 15.89 | −7.03 | −30.68% | 34,050 | 13,422 |
| | Product_Reviews_Written | 3.12 | 2.19 | −0.93 | −29.85% | 33,101 | 13,399 |
| | Social_Media_Engagement_Score | 31.87 | 23.16 | −8.71 | −27.34% | 31,331 | 12,669 |
| | Mobile_App_Usage | 20.71 | 16.08 | −4.63 | −22.36% | 31,987 | 13,013 |
| **Purchasing behaviour** | Total_Purchases | 13.85 | 11.36 | −2.49 | −17.96% | 35,517 | 14,443 |
| | Average_Order_Value | 118.38 | 134.76 | +16.38 | +13.84% | 35,550 | 14,450 |
| | Days_Since_Last_Purchase | 26.89 | 36.94 | +10.05 | +37.37% | 33,434 | 13,566 |
| | Cart_Abandonment_Rate | 54.15 | 64.15 | +10.00 | +18.46% | 35,528 | 14,442 |
| | Discount_Usage_Rate | 42.77 | 39.13 | −3.64 | −8.52% | 32,823 | 13,470 |
| **Customer experience** | Customer_Service_Calls | 5.19 | 6.90 | +1.72 | +33.15% | 35,442 | 14,390 |
| | Returns_Rate | 6.47 | 7.20 | +0.74 | +11.36% | 32,401 | 13,108 |
| **Financial behaviour** | Payment_Method_Diversity | 2.35 | 2.36 | +0.01 | +0.47% | 33,747 | 13,753 |
| | Lifetime_Value | 1,446.81 | 1,425.42 | −21.38 | −1.48% | 35,550 | 14,450 |
| | Credit_Balance | 2,088.59 | 1,664.20 | −424.39 | −20.32% | 31,670 | 12,830 |

**What the results mean.** A higher number is not automatically good or bad, so the direction of each difference has to be read in context. Churned customers differ in four main ways:

1. **They are less engaged.** All eight engagement measures are lower for churned customers, by 19% to 31%. For example, they log in 9.12 times on average against 12.64, and open emails at 15.89% against 22.93%.
2. **They buy less often and have been inactive for longer.** They average 11.36 purchases against 13.85, and 36.94 days since their last purchase against 26.89.
3. **They show more friction.** Higher cart abandonment (64.15% against 54.15%), more service calls (6.90 against 5.19), and a slightly higher returns rate (7.20% against 6.47%). Higher values on these three measures are the unhealthy direction, so they support the engagement and purchasing findings and do not contradict them.
4. **They spend more per order.** Their average order value is 134.76 against 118.38. This is the main difference that runs against the pattern of weaker behaviour, and Q6 examines it further.

Some measures show no real difference: membership years (2.98 in both groups), payment method diversity (2.35 against 2.36), and lifetime value (1,425.42 against 1,446.81, a 1.5% gap). Churned customers are also about 2.6 years younger on average, and have a lower average credit balance (1,664.20 against 2,088.59), although the meaning of that variable is not documented.

**Key insight.** Churned customers look different from retained customers mainly in how they behave (engagement, buying frequency, friction), not in how long they have been members or how much lifetime value they hold.

**Implications.** Averages show that the groups differ, not why, and they say nothing about how risk changes across the range of a behaviour. The behaviour-based questions (Q4 to Q7) address this. The nearly identical average lifetime value is the reason Q2 looks beyond averages.

---

### Q2. How much value is leaving with churned customers, and are we losing our best customers or our least valuable ones?

**Why it matters.** Two companies with the same churn rate can be in very different positions. Losing low-value customers is a nuisance. Losing the highest-value customers is a serious threat. The question tells management how urgent the problem is.

**Approach.** In two steps. First, I totalled and averaged `Lifetime_Value` by churn status and calculated the churned group's share of total value and of customers. Second, I split customers into four equal-sized value tiers using `pd.qcut` and calculated the churn rate within each tier.

**Results: value by churn status.**

| Churn status | Customers | Total lifetime value | Average lifetime value |
|---|---|---|---|
| Churned | 14,450 | 20,597,365.76 | 1,425.42 |
| Retained | 35,550 | 51,433,948.84 | 1,446.81 |

Churned customers are **28.9% of customers** and hold **28.6% of total lifetime value**.

**Results: churn by value tier** (12,500 customers in each tier; overall churn rate 28.9%).

| Value tier | Churn rate | Gap from overall (points) |
|---|---|---|
| Low | 41.3% | +12.4 |
| Mid-Low | 20.3% | −8.6 |
| Mid-High | 14.4% | −14.5 |
| High | 39.6% | +10.7 |

*(The gap column is calculated from the tier rates and the overall rate of 28.9%.)*

**What the results mean.** On the surface, the first table says the business has lost customers whose combined value is roughly in proportion to their number. The tier view shows this is misleading. Churn is highest at both ends of the value range and lowest in the middle, a **U-shape**. The totals look balanced because the two ends offset each other: low-value churners take little value with them, and high-value churners take a lot.

**Key insight.** The business is losing customers at both ends of the value distribution. The highest churn rate is among the lowest-value customers (41.3%), but the High tier is not far behind at 39.6%, which means nearly 4 in 10 of the most valuable customers have churned.

**Implications.** Churn is not only a low-value problem, so a retention programme aimed only at weak customers would miss the more costly loss. The High tier deserves its own investigation. Two cautions apply: lifetime value measures the value a customer has brought in, not future revenue, so 28.6% does not mean the business has lost 28.6% of its revenue, and the dataset does not state the currency or period. The notebook did not calculate how much lifetime value sits with churned customers in each tier, so the size of the High-tier loss in money terms is not yet quantified.

---

### Q3. Where is churn concentrated: by country, age group, tenure, or signup quarter?

**Why it matters.** Targeted action is cheaper than blanket action. If churn is concentrated in one segment, the business can focus there. If it is spread evenly, the cause is probably behavioural and not demographic.

**Approach.** I used `churn_summary` to calculate, for each of the four dimensions, the number of customers, the number who churned, the churn rate, and the gap from the overall rate. I then compared the dimensions by the spread between their highest and lowest churn rate. Age and tenure were converted to bands first (see 3.10).

**Results: by country** (sorted by churn rate).

| Country | Customers | Churned | Churn rate | Gap (points) |
|---|---|---|---|---|
| Australia | 4,061 | 1,214 | 29.9% | +1.0 |
| Canada | 6,023 | 1,768 | 29.4% | +0.5 |
| USA | 17,384 | 5,056 | 29.1% | +0.2 |
| India | 3,512 | 1,019 | 29.0% | +0.1 |
| UK | 7,534 | 2,169 | 28.8% | −0.1 |
| Germany | 4,925 | 1,420 | 28.8% | −0.1 |
| Japan | 2,548 | 709 | 27.8% | −1.1 |
| France | 4,013 | 1,095 | 27.3% | −1.6 |

**Results: by age band** (customers with a known age).

| Age band | Customers | Churned | Churn rate | Gap (points) |
|---|---|---|---|---|
| **18–24** | **6,637** | **3,211** | **48.4%** | **+19.5** |
| 25–34 | 12,382 | 3,232 | 26.1% | −2.8 |
| 35–44 | 15,145 | 3,868 | 25.5% | −3.4 |
| 45–54 | 9,548 | 2,492 | 26.1% | −2.8 |
| 55–64 | 3,187 | 849 | 26.6% | −2.3 |
| 65+ | 556 | 146 | 26.3% | −2.6 |

**Results: by tenure.**

| Tenure band | Customers | Churned | Churn rate | Gap (points) |
|---|---|---|---|---|
| Under 1 year | 6,767 | 1,941 | 28.7% | −0.2 |
| 1–2 years | 11,907 | 3,391 | 28.5% | −0.4 |
| 2–3 years | 10,594 | 3,120 | 29.5% | +0.6 |
| 3–5 years | 12,788 | 3,721 | 29.1% | +0.2 |
| 5+ years | 7,944 | 2,277 | 28.7% | −0.2 |

**Results: by signup quarter.**

| Signup quarter | Customers | Churned | Churn rate | Gap (points) |
|---|---|---|---|---|
| Q1 | 12,453 | 3,651 | 29.3% | +0.4 |
| Q2 | 12,521 | 3,715 | 29.7% | +0.8 |
| Q3 | 12,558 | 3,570 | 28.4% | −0.5 |
| Q4 | 12,468 | 3,514 | 28.2% | −0.7 |

**Results: which dimension separates churn most.**

| Dimension | Highest churn rate | Lowest churn rate | Spread (points) |
|---|---|---|---|
| Age band | 48.4% | 25.5% | **22.9** |
| Country | 29.9% | 27.3% | 2.6 |
| Signup quarter | 29.7% | 28.2% | 1.5 |
| Tenure band | 29.5% | 28.5% | 1.0 |

**What the results mean.** Age is the only dimension that matters, and the effect sits in one group. Customers aged 18–24 churn at 48.4%, which is 19.5 points (about 1.7 times) above the overall 28.9%. Every other age band sits in a narrow range of 25.5% to 26.6%, so this is a sharp difference at the youngest band and not a gradual age trend. The other bands look "below average" only because the 18–24 group pulls the overall rate up.

From the age table, the 18–24 band is about 14.0% of customers with a known age (6,637 of 47,455) but accounts for about 23.3% of their churners (3,211 of 13,798). *(These two percentages are calculated from the table above.)*

Country, tenure, and signup quarter show no meaningful differences. Every group sits within about 2 points of the overall rate (the largest gap is France at −1.6). In the tenure table, the 2–3 year band has the highest rate at 29.5%, but with a total spread of only 1.0 point this is not a pattern: there is no sign that new or long-standing customers leave more.

The signup quarters each hold almost exactly a quarter of customers (24.9% to 25.1%). The column contains only the labels Q1 to Q4 with no year, so it describes the season of joining, not a timeline.

**Key insight.** Churn is concentrated in one group: customers aged 18–24. Geography, tenure, and signup timing do not explain it.

**Implications.** The first place to look is what is different about the behaviour of 18–24 customers. Age was unknown for 2,545 customers (5%), who are excluded from the age comparison. An important caution on this finding appears in Section 8: age 18 alone contains 2,639 customers, about 40% of the 18–24 band.

---

### Q4. Do churned customers disengage before they leave?

**Why it matters.** Engagement is something the business can influence through email, app notifications, and personalisation. If lower engagement goes with churn, engagement metrics could act as an early-warning layer for a retention team.

**Approach.** I used the quartile-band comparison (technique 4.5) on eight engagement behaviours: logins, session duration, pages per session, mobile app usage, email open rate, social media engagement, wishlist items, and product reviews written. For each, customers with a recorded value were split into four equal groups from lowest to highest, and the churn rate was calculated in each.

**Results** (churn rate % by group; rows sorted by the size of the gap).

| Behaviour | Low | Mid-Low | Mid-High | High | High − Low (points) |
|---|---|---|---|---|---|
| Email_Open_Rate | 46.3 | 27.0 | 20.9 | 18.7 | −27.7 |
| Pages_Per_Session | 46.3 | 28.6 | 21.7 | 18.9 | −27.5 |
| Session_Duration_Avg | 46.4 | 25.7 | 20.5 | 19.1 | −27.3 |
| Mobile_App_Usage | 46.3 | 28.3 | 21.4 | 19.5 | −26.8 |
| Login_Frequency | 43.5 | 27.1 | 22.5 | 19.2 | −24.2 |
| Social_Media_Engagement_Score | 43.1 | 29.3 | 23.3 | 19.4 | −23.7 |
| Wishlist_Items | 42.6 | 24.6 | 20.5 | 19.9 | −22.7 |
| Product_Reviews_Written | 41.5 | 26.8 | 21.8 | 19.5 | −22.0 |

**What the results mean.** All eight behaviours show the same pattern. The lowest-engagement group churns at 41.5% to 46.4%, and the highest at 18.7% to 19.9%. In every case the High group churns less than the Low group, with gaps of 22.0 to 27.7 points. The fall in churn is steepest between the Low and Mid-Low groups.

**Key insight.** Engagement and retention move together across every type of interaction measured. Because the eight behaviours measure related things (customers who log in often also tend to browse more), they should be read as one theme, low engagement, and not as eight independent causes.

**Implications.** Customers in the lowest engagement group are a natural priority for retention efforts. A caution on the wording of the question: the data is a one-time snapshot with no dates, so it shows that churned customers *have* lower engagement, not that their engagement declined *before* they left. Also, customers with missing session duration or email open rate (who churned at about 41%) are not in those two rows (see 3.9).

---

### Q5. Is dissatisfaction driving churn: service calls, returns, and cart abandonment?

**Why it matters.** Engagement problems call for marketing. Friction problems, such as repeated calls to support, product returns, and abandoned checkouts, point to operations, support, and product teams. Knowing which kind of problem is associated with churn tells management who needs to act.

**Approach.** I reused the quartile-band comparison from Q4 on three friction behaviours: customer service calls, returns rate, and cart abandonment rate. The dataset has no direct satisfaction measure, so these three behaviours act as indirect signs of dissatisfaction.

**Results** (churn rate % by group).

| Behaviour | Low | Mid-Low | Mid-High | High | High − Low (points) |
|---|---|---|---|---|---|
| Cart_Abandonment_Rate | 18.6 | 19.9 | 24.7 | 52.6 | +33.9 |
| Customer_Service_Calls | 13.8 | 18.2 | 40.1 | 45.8 | +32.0 |
| Returns_Rate | 25.5 | 26.8 | 29.5 | 33.5 | +8.0 |

*(The Q7 ranking shows 34.0 for cart abandonment because it takes the range of the already-rounded group rates. The two figures describe the same result.)*

**What the results mean.** All three friction behaviours move in the same direction: higher friction goes with higher churn. The shapes differ:

- **Cart abandonment** stays between 18.6% and 24.7% for the lowest three groups, then jumps to 52.6% in the highest group. The risk sits at the top end.
- **Customer service calls** rise most between the Mid-Low (18.2%) and Mid-High (40.1%) groups, a step of 21.9 points, and reach 45.8% in the highest group.
- **Returns rate** rises gradually and has the smallest gap of the three (8.0 points).

**Key insight.** Cart abandonment and service calls show the strongest association with churn of any behaviour measured (Q7 confirms this). Returns rate is the weakest of the three.

**Implications.** The results justify looking at checkout difficulties and at customers who contact support repeatedly. The data cannot say whether service calls were resolved, why customers abandoned their carts, or whether these customers were dissatisfied, so the findings point to where to investigate and do not show that dissatisfaction causes churn. A high cart abandonment rate can also be ordinary shopping behaviour, which is why the pattern across groups (the jump in the top group) is more informative than the raw level.

---

### Q6. Does purchase behaviour and discount dependence signal churn risk?

**Why it matters.** This question contains two business worries. The first is whether customers who buy less often, or spend differently, are more likely to leave. The second is whether the business is buying loyalty with discounts: a heavy discount user might be a loyal bargain hunter, or someone who disappears when the deals stop. If discounts do not build repeat buying, they are lost margin.

**Approach.** I used four analyses: (a) the quartile-band comparison on total purchases, average order value, and discount usage rate; (b) a two-way grid of discount usage against purchase frequency, with a count grid to check the cell sizes; (c) recency bands for days since last purchase; and (d) the average-based comparison already shown in Q1.

**Results (a): quartile bands** (churn rate % by group).

| Behaviour | Low | Mid-Low | Mid-High | High | High − Low (points) |
|---|---|---|---|---|---|
| Total_Purchases | 45.5 | 23.2 | 23.0 | 23.2 | −22.3 |
| Average_Order_Value | 21.9 | 24.6 | 29.2 | 39.9 | +18.1 |
| Discount_Usage_Rate | 35.5 | 29.3 | 25.7 | 25.8 | −9.7 |

**Results (b): discount usage against purchase frequency** (churn rate %; rows are discount usage groups, columns are purchase frequency groups).

| Discount usage \ Purchases | Low | Mid-Low | Mid-High | High |
|---|---|---|---|---|
| **Low** | 49.0 | 29.9 | 30.6 | 31.4 |
| **Mid-Low** | 45.9 | 24.3 | 23.0 | 22.6 |
| **Mid-High** | 41.8 | 19.4 | 20.0 | 20.9 |
| **High** | 45.5 | 19.9 | 19.6 | 19.5 |

Customers per cell:

| Discount usage \ Purchases | Low | Mid-Low | Mid-High | High |
|---|---|---|---|---|
| **Low** | 3,104 | 3,098 | 2,982 | 2,449 |
| **Mid-Low** | 3,086 | 3,042 | 3,024 | 2,480 |
| **Mid-High** | 3,025 | 2,974 | 3,078 | 2,547 |
| **High** | 2,772 | 2,910 | 3,150 | 2,779 |

Every cell holds between 2,449 and 3,150 customers, so no cell is thin enough to be unreliable.

**Results (c): recency** (customers with a recorded value; overall churn rate 28.9%).

| Days since last purchase | Customers | Churned | Churn rate | Gap (points) |
|---|---|---|---|---|
| 0–14 days | 18,027 | 4,211 | 23.4% | −5.5 |
| 15–29 days | 11,462 | 3,114 | 27.2% | −1.7 |
| 30–59 days | 11,226 | 3,574 | 31.8% | +2.9 |
| 60–89 days | 3,972 | 1,515 | 38.1% | +9.2 |
| 90+ days | 2,313 | 1,152 | 49.8% | +20.9 |

**What the results mean.**

- **Purchase frequency is a cliff, not a slope.** Customers in the lowest purchase group churn at 45.5%, roughly double the rate of every other group (about 23%). Buying more than that does not lower churn further. What matters is whether a customer gets past a low number of purchases.
- **Higher order value goes with higher churn, and the effect accelerates at the top.** The churn rate rises from 21.9% to 39.9%, with the steps growing larger (+2.7, +4.6, +10.7 points), so the highest-spend quarter drives most of the effect. This is consistent with the Q1 average (134.76 for churned customers against 118.38).
- **Discount usage has a modest, one-directional association.** Customers who rarely use discounts churn more (35.5%) than those who use them moderately or heavily (about 26%). The effect levels off above the middle groups. Heavy discount users do not leave more often than others, so there is no sign that discounts attract customers who leave once the deals stop.
- **The grid separates the two factors.** Customers with the fewest purchases churn at 41.8% to 49.0% whatever their discount usage, so discounts do not rescue them. Once customers move beyond that lowest group, churn drops sharply to roughly 20% to 31% and does not fall further with more purchases. Discounts still play a smaller role: among customers who buy regularly, those who rarely use discounts churn at about 30% to 31%, compared with about 19.5% to 19.9% for heavy discount users.
- **Recency rises like a staircase and accelerates.** Churn goes from 23.4% to 49.8%, with larger steps at each stage (+3.8, +4.6, +6.3, +11.7 points). It passes the company average of 28.9% at around 30 days without a purchase.

**Key insight.** A regular buying habit is a stronger sign of retention than discount usage. The notebook's grid shows that encouraging discount use alone is not enough to retain customers who have not developed regular purchasing.

**Implications.** Two ideas are worth considering. First, helping low-frequency customers reach a second and third purchase is the most direct way to reduce churn in the highest-risk group. Second, the recency windows suggest points for win-back messaging (around 30 days and 60 days without a purchase). Recency is a late-stage sign, because a customer who has stopped buying has often already started to leave, and even in the 90+ group about half of customers are still retained, so it is a strong trigger, not a certain outcome. The associations with discount usage and order value do not show that discounts or order size cause retention or churn.

---

### Q7. Which behaviours are the strongest early-warning signals of churn?

**Why it matters.** A retention team cannot watch 15 behaviours, but it can watch three or four. Ranking the behaviours by how strongly they separate churners turns the earlier analyses into a short list of signals to monitor.

**Approach.** For 15 behaviours (the eight engagement behaviours, the three friction behaviours, total purchases, average order value, discount usage, and days since last purchase) I used the quartile-band comparison and calculated three measures. The **range** is the churn rate of the riskiest group minus that of the safest group. The **riskiest and safest groups** show the direction of the relationship. The **correlation** with `Churned` measures how consistently the two move together in a straight line. I excluded age and membership years (profile attributes), lifetime value and credit balance (financial attributes), and payment method diversity.

**Results** (sorted by range).

| Behaviour | Range (points) | Riskiest group | Safest group | Correlation with churn |
|---|---|---|---|---|
| Cart_Abandonment_Rate | 34.0 | High | Low | 0.28 |
| Customer_Service_Calls | 32.0 | High | Low | 0.29 |
| Email_Open_Rate | 27.6 | Low | High | −0.22 |
| Pages_Per_Session | 27.4 | Low | High | −0.23 |
| Session_Duration_Avg | 27.3 | Low | High | −0.23 |
| Mobile_App_Usage | 26.8 | Low | High | −0.22 |
| Login_Frequency | 24.3 | Low | High | −0.20 |
| Social_Media_Engagement_Score | 23.7 | Low | High | −0.19 |
| Wishlist_Items | 22.7 | Low | High | −0.20 |
| Total_Purchases | 22.5 | Low | Mid-High | −0.16 |
| Product_Reviews_Written | 22.0 | Low | High | −0.18 |
| Average_Order_Value | 18.0 | High | Low | 0.04 |
| Days_Since_Last_Purchase | 16.3 | High | Low | 0.15 |
| Discount_Usage_Rate | 9.8 | Low | Mid-High | −0.08 |
| Returns_Rate | 8.0 | High | Low | 0.05 |

**What the results mean.**

1. **Friction is the strongest signal.** Cart abandonment (34.0) and customer service calls (32.0) separate churners most clearly. The highest-abandonment and most-support-calls groups churn the most. This may point to checkout problems and repeated contact with support, though the data cannot show whether the calls were resolved.
2. **Low engagement is a consistent signal.** Email open rate, pages per session, session duration, app usage, logins, social media activity, wishlist items, and reviews all have ranges of 22 to 28 points, with lower engagement going with higher churn. These behaviours are related and should be treated as one theme, not eight separate causes.
3. **Purchase frequency is a strong signal.** The fewest-purchase group churns at about twice the rate of the rest (22.5 points).
4. **Order value is a meaningful signal that the correlation misses.** Its range is 18.0 points, yet its correlation is only 0.04. The reason is that the effect is concentrated in the top group instead of rising steadily, and a straight-line measure understates that kind of pattern. This is why I report both measures.
5. **Recency is a late-stage sign, and the quartile method understates it.** It ranks near the bottom (16.3 points) because the quartile split lumps every customer above about 41 days into one group. With the day-based bands in Q6, the range is 26.4 points (49.8% against 23.4%). I marked it in grey on the chart.
6. **Discount usage (9.8) and returns rate (8.0) are weak signals.**

**Key insight.** Friction signals (cart abandonment, service calls) rank highest, a broad low-engagement pattern follows, and low purchase frequency is also a strong marker. Together they describe a churned customer as one who engages less, buys rarely, and runs into more friction.

**Implications.** If a retention team monitored only a few signals, the strongest candidates from this ranking are cart abandonment, customer service calls, an engagement measure such as email open rate, and purchase frequency, with recency used as a trigger instead of an early warning. The notebook does not test how well a combination of these signals identifies churners, so that remains to be done (Section 8).

---

## 7. Overall Findings and Business Implications

### 7.1 What the analysis established

| # | Finding (supported by the data) | Interpretation | Recommendation to consider |
|---|---|---|---|
| 1 | 28.9% of customers (14,450 of 50,000) churned. | Churn is a substantial minority of the base and a meaningful retention problem. | Treat retention as a priority and track the churn rate as a baseline. |
| 2 | Churned customers are less engaged, buy less often, are inactive for longer, and show more friction signals, but have a higher average order value. Tenure and lifetime value are nearly identical in both groups. | Churn is associated with how customers behave, not how long they have been members. | Focus retention analysis and monitoring on behaviour. |
| 3 | Churned customers hold 28.6% of lifetime value (28.9% of customers), but churn is 41.3%, 20.3%, 14.4%, and 39.6% across the four value tiers. | The business loses customers at both ends of the value range, and similar averages hid this. | Investigate the High tier separately, and quantify the value lost in each tier. |
| 4 | Customers aged 18–24 churn at 48.4%, against 25.5% to 26.6% in every other age band. Country, tenure, and signup quarter are near flat. | Churn is concentrated in one age group, and geography, tenure, and signup timing do not explain it. | Examine the behaviour of 18–24 customers, and test the caution in Section 8 first. |
| 5 | All eight engagement measures show churn falling from 41.5%–46.4% in the lowest group to 18.7%–19.9% in the highest. | Low engagement is a consistent marker of churn risk. | Consider engagement-based monitoring and re-engagement for the lowest-engagement group. |
| 6 | Cart abandonment (52.6% churn in the top group) and service calls (40.1% to 45.8% in the top two groups) are the strongest friction signals. Returns is weak. | Checkout and repeated support contact are the main places where friction accompanies churn. | Investigate checkout experience and customers who contact support repeatedly. |
| 7 | The lowest purchase-frequency group churns at 45.5%, about double the rest. Discounts do not rescue low-frequency customers. | Building a buying habit matters more than discounts. | Consider programmes that move customers from a first purchase to a regular pattern. |
| 8 | Churn rises with inactivity, from 23.4% to 49.8%, passing the average at around 30 days. | Recency is a strong but late-stage signal. | Consider win-back messages around 30 and 60 days without a purchase. |

### 7.2 The broader pattern

Taken together, the analysis describes the churned customer as one who engages less across channels, buys infrequently, runs into more friction at checkout and with support, and has often gone longer without purchasing. Their order values are higher, and their tenure and average lifetime value look like those of retained customers. That last point is a warning about averages: the lifetime value comparison shows no difference, yet the value tiers show a clear pattern.

Two findings stand apart from the behavioural pattern and need attention in their own right. The first is the U-shaped churn across value tiers, which means a high-value group is leaving at a rate close to the lowest-value group. The second is the concentration of churn in customers aged 18–24.

### 7.3 Areas that may need management attention

1. **High-value customers.** Churn in the High value tier is 39.6%, 10.7 points above the overall rate.
2. **The 18–24 age group.** Churn is 48.4% in this group, and it accounts for roughly 23% of churners among customers with a known age.
3. **Low-frequency buyers.** The lowest purchase-frequency group churns at 45.5%.
4. **Checkout and support experience.** The strongest behavioural signals are cart abandonment and repeated service calls.

All four are associations in a snapshot. None of the recommendations above has been tested, and the notebook does not estimate what any retention action would achieve.

---

## 8. Limitations and Areas for Further Investigation

### 8.1 Limitations established by the notebook

1. **The data is a snapshot with no dates.** The dataset has no transaction dates, no churn date, and no time window for the churn label. The analysis can compare groups of customers but cannot show how a customer's behaviour changed before leaving, when churn happened, or whether churn is rising. For this reason Q4 can show that churned customers *have* lower engagement, but not that they *disengaged before* leaving, and "early warning" in Q7 describes plausibility, not demonstrated order.
2. **The findings are associations.** Group comparisons cannot establish that any behaviour causes churn. No statistical significance tests were run. The groups are large (thousands of customers each), but small differences, such as the 1 to 2 point gaps across countries and signup quarters, should not be read as patterns.
3. **Missing values were left in place, and some gaps are informative.** Customers with a missing `Session_Duration_Avg` or `Email_Open_Rate` churned at about 41% against about 28% for the rest (3.9). Those customers are excluded from the analyses of those two variables, so the results for them describe only customers with recorded values. The missingness check should also be re-run on the cleaned data.
4. **Variable definitions are not documented.** The dataset has no data dictionary. The currency and period of `Lifetime_Value`, the meaning of `Credit_Balance`, the exact definition of `Discount_Usage_Rate`, the time window for `Churned`, and the units of `Session_Duration_Avg` are not stated, and my interpretation of the variables rests on their names and value ranges.
5. **Invalid values were handled by rules, not by checking the source.** I could not verify the true values of the 327 cells I set to missing. The 11,241 non-whole `Total_Purchases` values (22.5% of rows) were identified but not changed. Extreme but possible values, such as an average order value of 9,666.38, were not altered.
6. **The age finding needs checking at single-year level.** The age value counts show 2,639 customers aged exactly 18, compared with 493 aged 19 and 550 aged 20. That is a much larger group than the neighbouring ages, and it makes up about 40% of the 18–24 band (2,639 of 6,637). A spike at the lowest allowed age is a pattern that can appear when younger ages are recorded as 18 in the source. This is my reading of the pattern, and the notebook does not examine it. Because 18–24 is the headline finding of Q3, the churn rate of age 18 should be compared with ages 19 to 24 before the finding is relied on.
7. **Some method choices affect the results.** The quartile groups for tied or whole-number variables may not be exactly equal in size. The ranking in Q7 is sensitive to how groups are cut (recency ranks lower with quartiles than with day bands) and the correlation understates patterns that are not straight lines (average order value). The behaviours overlap, so the ranking does not isolate independent effects. The spread used in Q3 is affected by group size: smaller groups swing more by chance.
8. **The scope is descriptive.** The notebook lists nine business questions but answers seven. It does not segment customers by value and risk (Q8), size the financial opportunity (Q9), quantify the value lost in each tier, test combinations of signals, or build a predictive model.
9. **The data's origin matters for generalisation.** It is a public Kaggle dataset. I have not verified how it was produced, and some patterns, such as an almost perfectly even split across signup quarters (each about 25%), are more typical of simulated data. The findings describe this dataset and should not be assumed to hold for any particular real business.

<!-- CONFIRM: Limitation 9 is my observation. Keep, soften, or delete it as you see fit. -->

### 8.2 Areas for further investigation

- **Test the age result at single-year level.** Compare the churn rate at age 18 with ages 19 to 24, and look at what distinguishes 18–24 customers' behaviour.
- **Quantify value lost by tier.** Calculate the share of total lifetime value that sits in churned customers within each tier, especially the High tier.
- **Re-run the missing-value check on the cleaned data**, and decide whether missingness in session duration and email open rate should be treated as a signal in its own right.
- **Test combinations of signals.** Count how many warning signs each customer shows and see how churn changes, and how well a simple rule identifies churners.
- **Answer Q8 and Q9.** Combine value and risk to prioritise customers, then estimate the size of the opportunity under stated assumptions.
- **Obtain dates and a data dictionary,** which would allow trend, timing, and cohort questions to be answered.
- **Build and evaluate a predictive model,** as a future phase. It is not part of this project.

---

## 9. Conclusion

This project took a customer table of 50,000 records and worked through it in stages: inspecting and cleaning the data, measuring churn, valuing it, locating it, and examining the behaviours that accompany it.

The cleaning stage shaped how far the results can be trusted. I found and handled impossible values in four columns by blanking only the affected cells, which left all 50,000 customers in the analysis. I chose not to fill or delete the existing missing values, and I tested whether the gaps were linked to churn, which showed that missing values in two engagement columns are not random.

The analysis found that 28.9% of customers churned. Churned customers look different in behaviour, not in tenure or average value: they engage less, buy less often, have been inactive for longer, and meet more friction. Three findings go beyond that general pattern. Churn follows a U-shape across customer value, so a high-value group is leaving at nearly the rate of the lowest-value group, even though average lifetime value looks the same for churned and retained customers. Churn is concentrated in customers aged 18–24 (48.4%), while country, tenure, and signup quarter show no meaningful differences. And a regular buying habit matters more than discount usage: customers with the fewest purchases churn at about double the rate of the rest, whatever their discount use.

For a retention team, the practical value is a short list of where to look: high-value customers, the youngest age group, low-frequency buyers, checkout and support friction, and win-back timing around 30 and 60 days of inactivity. The results are associations in a snapshot, so they identify where to investigate and which signals to monitor, not what causes customers to leave. The next steps are to check the age finding at single-year level, quantify the value at risk, test how well combined signals identify churners, and extend the work to customer prioritisation and, later, predictive modelling.
