# Customer Churn Analysis: Who Leaves, What It Costs, and What to Watch

An exploratory analysis of 50,000 e-commerce customers in Python, built to answer a practical retention question: **who is churning, what is it costing, and which behaviours go with it?**

**Tools:** Python (pandas, NumPy, Matplotlib, Seaborn) · Jupyter Notebook
**Data:** Customer Engagement and Churn Analytics Dataset from Kaggle· 50,000 customers· 25 variables
**Scope:** Data cleaning, exploratory analysis, and seven business questions. The analysis is descriptive. It finds patterns and associations and does not include a predictive model.

![View csv file here](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/b182e8bf5a6e4ea5599a2039b75bba184116bc6b/eCommerce-dataset.csv)

![View notebook (HTML file) here](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/b182e8bf5a6e4ea5599a2039b75bba184116bc6b/Ecom_project%20(1).html)

![View notebook (ipynb file) here](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/b182e8bf5a6e4ea5599a2039b75bba184116bc6b/Ecom_project.ipynb)

---

## 1. Project Overview

Customer churn is the loss of customers who stop buying from, or stop subscribing to, a business. For an e-commerce platform it matters because each departing customer takes future purchases with them, and keeping an existing customer is generally less costly than winning a new one. A retention team needs to know how many customers are leaving, how much value goes with them, who they are, and which behaviours go with leaving.

This project investigates those questions for a platform with 50,000 customers. I set out to measure the overall churn rate, establish how much customer value is leaving, find where churn is concentrated, and rank the behaviours that accompany it, while being clear about what the data cannot show.

### 1.1 Objectives

I set out to:

- Measure the overall churn rate and describe how churned customers differ from retained customers.
- Establish how much customer value is leaving, and whether the business is losing its most valuable or its least valuable customers.
- Find where churn is concentrated across country, age, tenure, and signup quarter.
- Examine which engagement, friction, and purchasing behaviours accompany churn, and rank them as potential warning signals.
- Turn the technical results into findings a retention or marketing team could act on, while being clear about what the data cannot show.

### 1.2 Business questions

The notebook opens with 7 business questions:

1. **Q1.** What is our churn rate, and how do churned customers differ from retained ones?
2. **Q2.** How much value is leaving with churned customers, and are we losing our best customers or our least valuable ones?
3. **Q3.** Where is churn concentrated: by country, age group, tenure, or signup quarter?
4. **Q4.** Do churned customers disengage before they leave?
5. **Q5.** Is dissatisfaction driving churn: service calls, returns, and cart abandonment?
6. **Q6.** Does purchase behaviour and discount dependence signal churn risk?
7. **Q7.** Which behaviours are the strongest early-warning signals of churn?


### 1.3 Scope and approach

The work follows a deliberate order: inspect and clean the data, establish the baseline churn rate, measure what churn costs in value, locate it across customer segments, and then examine behaviour. Each stage uses the previous one. The data is a snapshot with no transaction dates, so the analysis compares groups of customers. It cannot follow an individual customer over time.

## 2. Data Understanding

### 2.1 Source and structure

The data was loaded from `eCommerce-dataset.csv`. It has **50,000 rows and 25 columns**. Each row is a single customer. There is no customer identifier column. Of the 25 columns, 19 are stored as decimal numbers (`float64`), 2 as integers (`Login_Frequency` and `Churned`), and 4 as text (`Gender`, `Country`, `City`, `Signup_Quarter`).

The dataset arrived without a data dictionary, so the meaning of each variable is interpreted from its name and its range of values.


### 2.2 Variables

I grouped the variables by what they describe. The notebook uses the same five groupings when presenting the churned-versus-retained profile (Q1).

- **Customer profile and lifecycle:** Age, Gender, Country, City, Membership_Years, Signup_Quarter
- **Engagement and interaction:** Login_Frequency, Session_Duration_Avg, Pages_Per_Session, Wishlist_Items, Email_Open_Rate, Product_Reviews_Written, Social_Media_Engagement_Score, Mobile_App_Usage
- **Purchasing behaviour:** Total_Purchases, Average_Order_Value, Days_Since_Last_Purchase, Cart_Abandonment_Rate, Discount_Usage_Rate
- **Customer experience:** Customer_Service_Calls, Returns_Rate
- **Financial behaviour:** Payment_Method_Diversity, Lifetime_Value, Credit_Balance
- **Outcome:** Churned (0 = retained, 1 = churned)

Several count-type columns are stored as decimals. This is a side effect of missing values: pandas stores a missing value as a floating-point `NaN`, so a column containing even one missing value is converted from integer to float. I noted this in the notebook when I inspected `Age`.

### 2.3 First look at the outcome

Of the 50,000 customers, **35,550 were retained (71.1%)** and **14,450 churned (28.9%)**. The outcome is moderately imbalanced rather than extremely so.

### 2.4 What the first inspection revealed

I began with `df.shape`, `df.head()`, `df.info()`, a transposed `df.describe()`, and a count of missing values per column. The `describe()` output, and in particular the minimum and maximum of each column, exposed the data quality problems documented in Section 3: an age range of 5 to 200, a purchase count as low as −13 with a maximum of 128.7, and two rate columns that exceed 100. The rate variables (cart abandonment, discount usage, returns, email open rate) are expressed on a 0–100 scale, judging by their typical values.

---

## 3. Data Cleaning and Preprocessing

### 3.1 Summary of operations

| Operation | Outcome |
|---|---|
| Quality inspection (shape, types, summary statistics, null counts) | Identified impossible values and missing values |
| Duplicate check | 0 duplicate rows |
| Category consistency check (Gender, Country) | No spelling variants found |
| Investigation of invalid values (Age, Total_Purchases, rate columns) | 327 invalid cells identified across four columns |
| Cross-column consistency check (purchases, order value, lifetime value) | Purchase count identified as the faulty field in negative rows |
| Problems-per-row check | 326 rows affected; only 1 row had two problems |
| Working copy and cell-level blanking | Invalid cells set to missing; all 50,000 rows retained |
| Missing-value review | Left as missing; non-null counts reported with results |
| Missingness-versus-churn check | Some gaps are linked to churn (see 3.9) |
| Derived columns and helper functions | Five derived columns; four helper functions |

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


| Column | Problem | Rows affected | Rule applied |
|---|---|---|---|
| **Age** | Minimum 5, maximum 200 | 30 below 18 (age 5: 16 rows; age 10: 14 rows); 20 above 100 (age 150: 9 rows; age 200: 11 rows) | Age below 18 or above 100 is invalid |
| **Total_Purchases** | Negative counts (minimum −13) | 40 | Negative values are invalid |
| **Cart_Abandonment_Rate** | Maximum 143.74 on a 0–100 scale | 30 above 100 | Values above 100 are invalid |
| **Discount_Usage_Rate** | Maximum 116.64 on a 0–100 scale | 207 above 100 | Values above 100 are invalid |

**Age:** An online shopping platform is not expected to have customers aged 5 or 10 (except of course a platform has parental guidance rules that covers that), and an age of 150 or 200 is impossible. I recorded in the notebook that any age under 18 should be investigated. The value counts show why a cut-off at 18 is a reasonable boundary: the valid ages form a continuous range from 18 to 75, and there are no customers aged 11 to 17. The values 5, 10, 150, and 200 are isolated and sit outside that range.

**Total_Purchases:** This column counts purchases, so it should be neither negative nor fractional. I found 40 negative values and 11,241 values that are not whole numbers. I treated these two problems differently (see 3.7).

**Rate columns:** Cart abandonment, discount usage, returns, email open rate, and social media engagement are all percentages on a 0–100 scale. I tested all five for values above 100 or below 0. Only cart abandonment (30 rows) and discount usage (207 rows) exceeded 100. None had negative values.

### 3.5 Cross-column consistency check

For the negative `Total_Purchases` rows I looked at the other two money-related columns. Those rows still had positive values for `Average_Order_Value` and `Lifetime_Value`. For example, a row with −9.1 purchases had an average order value of 285.01 and a lifetime value of 4,885.17. In contrast, every row with `Total_Purchases` equal to zero had a `Lifetime_Value` of zero, which is consistent. There are nine such rows, and each still carries an average order value.

**Interpretation:** A customer with a positive lifetime value must have bought something, so for the negative rows the purchase count looks like the faulty field, not the order value or lifetime value. This supports blanking only the faulty cell and keeping the rest of the row.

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

**Inventory:** Fourteen columns contain missing values, ranging from 0.3% (`Customer_Service_Calls`, 168 rows) to 12.0% (`Social_Media_Engagement_Score`, 6,000 rows). The largest gaps are in the engagement and financial columns, for example `Credit_Balance` (5,500 rows, 11.0%) and `Mobile_App_Usage` (5,000 rows, 10.0%).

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

**Interpretation:** Missingness is not random in every column. In at least two engagement columns, customers with no recorded value are more likely to have churned. 

### 3.10 Derived columns

I created these columns on the working copy to make the segment comparisons possible. Each keeps the original column intact.

| New column | Built from | Method |
|---|---|---|
| `Churn_status` | `Churned` | Mapped 0 to "Retained" and 1 to "Churned" |
| `LTV_Tier` | `Lifetime_Value` | Split into four equal-sized groups (quartiles): Low, Mid-Low, Mid-High, High (12,500 customers each) |
| `Age_Band` | `Age` | Fixed ranges: 18–24, 25–34, 35–44, 45–54, 55–64, 65+ |
| `Tenure_Band` | `Membership_Years` | Fixed ranges: under 1 year, 1–2, 2–3, 3–5, 5+ years |
| `Recency_Band` | `Days_Since_Last_Purchase` | Fixed ranges: 0–14, 15–29, 30–59, 60–89, 90+ days |

**Why two different banding methods:** For customer value I used equal-sized quartile groups (`pd.qcut`). As I documented in the notebook, this ranks customers by lifetime value and splits them at the 25th, 50th, and 75th percentiles, so each tier holds the same share of the customer base and the churn rates are directly comparable. For age, tenure, and recency I used fixed ranges (`pd.cut`), because those ranges carry business meaning ("under 25", "less than a year", "90 or more days inactive"), which a quartile boundary does not.

The widest band, "90+ days", is open-ended. The data ends at 287 days, and the upper edge of 400 in the code is only a ceiling. The last band holds 2,313 customers, so splitting it further would have produced small groups.

### 3.11 Reusable functions

To keep every comparison consistent, I wrote four helper functions once and reused them. `churn_summary` groups customers by any column and returns the number of customers, the number who churned, the churn rate, and the gap from the overall rate in percentage points (used in Q3 and for recency in Q6). `ladder` takes a list of behaviours, splits customers into four equal groups from lowest to highest on each, and returns the churn rate of each group plus the gap between the highest and lowest (used in Q4 to Q7). `plot_ladder` and `plot_churn` draw the labelled heat maps and bar charts.

Using one function for all groups guarantees that the churn rate and the gap are calculated the same way everywhere, and it avoids repeating the same code for each variable.

---

## 4. Exploratory Data Analysis: Approach and Techniques

Two ideas underpin most of the analysis. `Churned` is 0 or 1, so its average for any group of customers is that group's churn rate, and one calculation serves every comparison. And a group's rate is judged against the overall 28.9% (or against another group) in percentage points: 48.4% against 28.9% is a gap of 19.5 points.

**4.1 Baseline churn measurement:** Counts and percentages of each churn status, and the average of the `Churned` column, give the overall rate that every later comparison is judged against. 14,450 of 50,000 customers churned (28.9%).

**4.2 Profile comparison of group averages:** I grouped customers by churn status and compared the average of every numeric variable, with the difference, the percentage difference, and the number of customers behind each average, arranged in five themes. It works as a screening step that shows which variables differ most. Churned customers show lower engagement, fewer purchases, longer inactivity, more friction, and a higher order value, while membership years and payment method diversity are equal.

**4.3 Value concentration and value tiers:** I compared the churned group's share of lifetime value with its share of customers, then split customers into four equal-sized value tiers and calculated churn in each. The tiers revealed what the averages hid: a similar share of value (28.6%) and customers (28.9%), but a U-shaped churn pattern across tiers.

**4.4 Segment comparison by category or band:** One function summarises churn for any grouping, and the spread between the highest and lowest rate ranks the four dimensions. Customer counts sit next to the rates, which guards against reading too much into small groups. Age separates churn far more than anything else (spread 22.9 points), while country, signup quarter, and tenure are near flat.

**4.5 Quartile-band comparison (the "ladder"):** For each behaviour, customers with a recorded value are split into four equal groups from lowest to highest, and churn is calculated in each. The gap between the highest and lowest group is in churn-rate points for every behaviour, so behaviours with different units compare on one scale. It also shows the shape of a relationship (steady slope, sudden jump, flat line), and a few extreme values cannot dominate it.

**4.6 Two-way grid:** A pivot table of discount usage group against purchase frequency group, with a grid of customer counts. A single comparison cannot say whether a discount effect is real or only reflects how often customers buy, and the grid separates the two. Purchase frequency turned out to be the stronger factor.

**4.7 Recency bands:** Fixed day windows turn inactivity into trigger points for action. Churn climbs from 23.4% to 49.8% as inactivity grows.

---

## 5. Business Questions, Findings, and Insights

### Q1. What is our churn rate, and how do churned customers differ from retained ones?

![Customers by churn status](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/215d50fb0aa5d9c522f7cefa5acc12d9a0619509/01_customers_by_churn_status.png)

The churn rate is the first thing a retention team needs to know, because it sets the size of the problem. The comparison of churned and retained customers is a screening step: it shows which characteristics differ, so the deeper analyses can focus there.
I counted customers in each churn group, converted the counts to percentages, and confirmed the churn rate as the average of the 0/1 `Churned` column. I then compared the average of every numeric variable between the two groups (technique 4.2), reporting the number of customers with a recorded value behind each average.

**Results: churn rate.** 35,550 customers were retained (71.1%) and 14,450 churned (28.9%). The overall churn rate is **28.9%** (14,450 customers out of 50,000).

---
### Q2. How much value is leaving with churned customers, and are we losing our best customers or our least valuable ones?

![Churn rate by value tier](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/6a89eb9c9d6e644de6393e67fa8a0685ebaa3c55/02_churn_rate_by_value_tier.png)

**Why it matters.** Two companies with the same churn rate can be in very different positions. Losing low-value customers is a nuisance. Losing the highest-value customers is a serious threat. The question tells management how urgent the problem is.

**Approach.** In two steps. First, I totalled and averaged `Lifetime_Value` by churn status and calculated the churned group's share of total value and of customers. Second, I split customers into four equal-sized value tiers using `pd.qcut` and calculated the churn rate within each tier.

**Results: value by churn status.** The 14,450 churned customers hold a total lifetime value of 20,597,365.76 (an average of 1,425.42 each). The 35,550 retained customers hold 51,433,948.84 (an average of 1,446.81 each). Churned customers are **28.9% of customers** and hold **28.6% of total lifetime value**.

**Results: churn by value tier.** Each tier holds 12,500 customers, and the overall churn rate is 28.9%. The churn rate is 41.3% in the Low tier (12.4 points above the overall rate), 20.3% in the Mid-Low tier (8.6 points below), 14.4% in the Mid-High tier (14.5 points below), and 39.6% in the High tier (10.7 points above). 

**Key insight.** The business is losing customers at both ends of the value distribution. The highest churn rate is among the lowest-value customers (41.3%), but the High tier is not far behind at 39.6%, which means nearly 4 in 10 of the most valuable customers have churned.

---
### Q3. Where is churn concentrated: by country, age group, tenure, or signup quarter?

**Why it matters.** Identifying high-churn segments helps target retention efforts.

**Approach.** Using `churn_summary`, I compared customer counts, churn rates, and the highest-to-lowest rate spread across the four dimensions. Age and tenure were grouped into bands.

**Results.**
- **Country:** Rates ranged from 27.3% (France) to 29.9% (Australia), a 2.6-point spread. The USA had the largest customer base (17,384) at 29.1%.
- **Age:** The 18–24 group recorded 48.4% churn (3,211 of 6,637), while other age bands ranged from 25.5% to 26.6%.
- **Tenure:** Rates ranged from 28.5% (1–2 years) to 29.5% (2–3 years).
- **Signup quarter:** Rates ranged from 28.2% (Q4) to 29.7% (Q2).

**Key insight.** Churn is concentrated among customers aged 18–24; country, tenure, and signup quarter show little variation.

---
### Q4. Do churned customers disengage before they leave?

![Churn rate by engagement metrics](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/607588214aa27476efb09b7c354ded3ed191b07a/03_engagement_ladder_heatmap.png)

**Why it matters:** Engagement is something the business can influence through email, app notifications, and personalisation. If lower engagement goes with churn, engagement metrics could act as an early-warning layer for a retention team.

**Approach:** I used the quartile-band comparison on eight engagement behaviours: logins, session duration, pages per session, mobile app usage, email open rate, social media engagement, wishlist items, and product reviews written. For each, customers with a recorded value were split into four equal groups from lowest to highest, and the churn rate was calculated in each.

**Results:** In every case churn falls steadily as engagement rises, from the lowest group to the highest: email open rate from 46.3% to 18.7% (a gap of 27.7 points), pages per session from 46.3% to 18.9% (27.5), session duration from 46.4% to 19.1% (27.3), mobile app usage from 46.3% to 19.5% (26.8), logins from 43.5% to 19.2% (24.2), social media engagement from 43.1% to 19.4% (23.7), wishlist items from 42.6% to 19.9% (22.7), and product reviews written from 41.5% to 19.5% (22.0). The biggest fall comes between the lowest and second-lowest groups: for email open rate, churn drops from 46.3% to 27.0% in one step. See Chart 3.

**Key insight:** Engagement and retention move together across every type of interaction measured. Because the eight behaviours measure related things (customers who log in often also tend to browse more), they should be read as one theme, low engagement, and not as eight independent causes.

---

### Q5. Is dissatisfaction driving churn: service calls, returns, and cart abandonment?

![Churn rate by friction level](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/607588214aa27476efb09b7c354ded3ed191b07a/04_friction_ladder_heatmap.png)

**Why it matters:** Engagement problems call for marketing. Friction problems, such as repeated calls to support, product returns, and abandoned checkouts, point to operations, support, and product teams. Knowing which kind of problem is associated with churn tells management who needs to act.

**Approach:** I reused the quartile-band comparison from Q4 on three friction behaviours: customer service calls, returns rate, and cart abandonment rate. The dataset has no direct satisfaction measure, so these three behaviours act as indirect signs of dissatisfaction.

**Results:** Cart abandonment stays between 18.6% and 24.7% across the lowest three groups, then jumps to 52.6% in the highest group, a gap of 33.9 points. Customer service calls rise from 13.8% in the lowest group to 18.2% in the second, then jump to 40.1% in the third and 45.8% in the highest, a gap of 32.0 points. Returns rate rises gradually from 25.5% to 26.8%, 29.5%, and 33.5%, the smallest gap of the three at 8.0 points. 

**Key insight.** Cart abandonment and service calls show the strongest association with churn of any behaviour measured (Q7 confirms this). Returns rate is the weakest of the three.

---

### Q6. Does purchase behaviour and discount dependence signal churn risk?

**Why it matters:** This question contains two business worries. The first is whether customers who buy less often, or spend differently, are more likely to leave. The second is whether the business is buying loyalty with discounts: a heavy discount user might be a loyal bargain hunter, or someone who disappears when the deals stop. If discounts do not build repeat buying, they are lost margin.

**Approach.** I used three analyses: (a) the quartile-band comparison on total purchases, average order value, and discount usage rate; (b) a two-way grid of discount usage against purchase frequency, with a second grid of customer counts to check the cell sizes; and (c) recency bands for days since last purchase.

**Results (a): quartile bands.**

- *Total purchases:* the lowest group churns at 45.5%, and the other three are almost identical at 23.2%, 23.0%, and 23.2%, a gap of 22.3 points.
- *Average order value:* churn rises from 21.9% in the lowest group to 24.6%, 29.2%, and 39.9% in the highest, a gap of 18.1 points. The steps grow larger toward the top (2.7, 4.6, and 10.7 points).
- *Discount usage rate:* churn falls from 35.5% in the lowest group to 29.3%, 25.7%, and 25.8%, a gap of 9.7 points.

**Results (b): discount usage against purchase frequency.** In the lowest purchase-frequency column, churn is 49.0% for the lowest discount group, 45.9% for Mid-Low, 41.8% for Mid-High, and 45.5% for the highest discount group. In the other three purchase columns, the lowest-discount row churns at 29.9%, 30.6%, and 31.4%, and the highest-discount row at 19.9%, 19.6%, and 19.5%, with the middle two rows in between (19.4% to 24.3%). Every cell holds between 2,449 and 3,150 customers, so none is too thin to rely on.

![Churn rate by discount vs purchase frequency](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/ea9235187ec4f0d0643c4e97dd4cd432795c499f/05_discount_vs_purchase_frequency_heatmap.png)

**Results (c): recency.** Churn rises with every step of inactivity: 23.4% for 0–14 days (18,027 customers), 27.2% for 15–29 days (11,462), 31.8% for 30–59 days (11,226), 38.1% for 60–89 days (3,972), and 49.8% for 90 or more days (2,313). The steps grow larger (3.8, 4.6, 6.3, and 11.7 points), and the rate passes the company average of 28.9% in the 30–59 day window.

![Churn rate by recency band](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/ea9235187ec4f0d0643c4e97dd4cd432795c499f/06_churn_rate_by_recency.png)

**Key insight.** A regular buying habit is a stronger sign of retention than discount usage. The grid shows that encouraging discount use alone is not enough to retain customers who have not developed regular purchasing.

---
### Q7. Which behaviours are the strongest early-warning signals of churn?

![Churn rate by behavioral signals](https://github.com/Princess-Okere/ecommerce-customer-churn-analysis/blob/57f5548db6f164c967c96d556a499e4f59cf6a53/07%20behavior%20signal%20ranking..png)

**Why it matters:** A retention team cannot watch 15 behaviours, but it can watch three or four. Ranking the behaviours by how strongly they separate churners turns the earlier analyses into a short list of signals to monitor.

**Approach:** For 15 behaviours (the eight engagement behaviours, the three friction behaviours, total purchases, average order value, discount usage, and days since last purchase) I used the quartile-band comparison and calculated three measures. The **range** is the churn rate of the riskiest group minus that of the safest group. The **riskiest and safest groups** show the direction of the relationship. The **correlation** with `Churned` measures how consistently the two move together in a straight line. I excluded age and membership years (profile attributes), lifetime value and credit balance (financial attributes), and payment method diversity.

**Results:** Ranked by range:

- **Friction leads:** Cart abandonment has a range of 34.0 points and customer service calls 32.0. For both, the highest group is riskiest and the lowest safest, and the correlations with churn are 0.28 and 0.29.
- **Engagement follows:** Email open rate (27.6), pages per session (27.4), session duration (27.3), mobile app usage (26.8), login frequency (24.3), social media engagement (23.7), wishlist items (22.7), and product reviews written (22.0). For all eight, the lowest group is riskiest and the highest safest, with correlations between −0.18 and −0.23.
- **Purchase frequency** has a range of 22.5 (riskiest group Low, safest Mid-High; correlation −0.16).
- **Average order value** has a range of 18.0 (riskiest High, safest Low), but a correlation of only 0.04.
- **Days since last purchase** has a range of 16.3 (riskiest High, safest Low; correlation 0.15).
- **Discount usage** (range 9.8, correlation −0.08) and **returns rate** (range 8.0, correlation 0.05) are the weakest.

**Key insight.** Friction signals (cart abandonment, service calls) rank highest, a broad low-engagement pattern follows, and low purchase frequency is also a strong marker. Together they describe a churned customer as one who engages less, buys rarely, and runs into more friction.

---

## 6. Overall Findings and Business Implications

### 6.1 The broader pattern

Taken together, the analysis describes the churned customer as one who engages less across channels, buys infrequently, runs into more friction at checkout and with support, and has often gone longer without purchasing. Their order values are higher, and their tenure and average lifetime value look like those of retained customers. That last point is a warning about averages: the lifetime value comparison shows no difference, yet the value tiers show a clear pattern.

Two findings stand apart from the behavioural pattern and need attention in their own right. The first is the U-shaped churn across value tiers, which means a high-value group is leaving at a rate close to the lowest-value group. The second is the concentration of churn in customers aged 18–24.

### 6.2 Areas that may need management attention

1. **High-value customers:** Churn in the High value tier is 39.6%, 10.7 points above the overall rate.
2. **The 18–24 age group:** Churn is 48.4% in this group, and it accounts for roughly 23% of churners among customers with a known age.
3. **Low-frequency buyers:** The lowest purchase-frequency group churns at 45.5%.
4. **Checkout and support experience:** The strongest behavioural signals are cart abandonment and repeated service calls.

All four are associations in a snapshot. None of the recommendations above has been tested, and the notebook does not estimate what any retention action would achieve.

---

## 7. Conclusion

This project took a customer table of 50,000 records and worked through it in stages: inspecting and cleaning the data, measuring churn, valuing it, locating it, and examining the behaviours that accompany it.

The cleaning stage shaped how far the results can be trusted. I found and handled impossible values in four columns by blanking only the affected cells, which left all 50,000 customers in the analysis. I chose not to fill or delete the existing missing values, and I tested whether the gaps were linked to churn, which showed that missing values in two engagement columns are not random.

The analysis found that 28.9% of customers churned. Churned customers look different in behaviour, not in tenure or average value: they engage less, buy less often, have been inactive for longer, and meet more friction. Three findings go beyond that general pattern. Churn follows a U-shape across customer value, so a high-value group is leaving at nearly the rate of the lowest-value group, even though average lifetime value looks the same for churned and retained customers. Churn is concentrated in customers aged 18–24 (48.4%), while country, tenure, and signup quarter show no meaningful differences. And a regular buying habit matters more than discount usage: customers with the fewest purchases churn at about double the rate of the rest, whatever their discount use.

For a retention team, the practical value is a short list of where to look: high-value customers, the youngest age group, low-frequency buyers, checkout and support friction, and win-back timing around 30 and 60 days of inactivity. The results are associations in a snapshot, so they identify where to investigate and which signals to monitor, not what causes customers to leave. 




