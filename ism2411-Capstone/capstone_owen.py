# ISM2411 Capstone Project - Retail Sales Analysis
# Author: Owen Thompson
# Instructor: Dr. Markum Reed
# Date: December 6, 2026

# Business Questions:
#1. Which product category drives the most revenue, and is that consistent across all four regions?
#2. Which categories are returned most often, and what do returns cost?
#3. How do Corporate customers differ from Consumers in average order size, and what is driving the gap?
#4. Is there a seasonal pattern in sales? Which months are strongest, and by how much above the annual average?

#Issues in the data:
# - Column names have spaces and capitalizations.
# - 17 order dates are blank and about 77 more do not parse. Some are really bad, but others are just typed the wrong way.
# - The unit price has a "$" symbol.
# - 148 prices are negative (returns).
# - There are like 41 spelling errors in the categories.
# - 134 regions and 107 quantities are blank.
# - Quantity sold has 9999 as a placeholder and some 0 values.
# - 40 rows are duplicates.

# AI disclosure:
# I used Claude to explain what to do with the data and I will probobly be asking it any other questions I have so I don't send you a bunch of emails. My friend Tyler also offered to help me, he isn't AI, but he is smart.

from pathlib import Path
import pandas as pd

import matplotlib
import seaborn as sns
import matplotlib.pyplot as plt

# work with this file so the script runs on a fresh download of the repo
BASE = Path(__file__).resolve().parent
(BASE / "data").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

# Step 1: Load the data
data_file = BASE / "data" / "capstone_retail.csv"
df = pd.read_csv(data_file)
print("Raw Shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# Step 2: Clean the files

# standardize column names by removing spaces and capitols
df.columns = df.columns.str.lower().str.replace(" ", "_")
# remove rows missing order dates so we can track seasonal sales
before = len(df)
df = df.dropna(subset=["order_date"])
print(f"Dropped {before - len(df)} rows with missing order_date.")
# parse order_dat format =mixed lets pandas read each value on its own so no matter how the date is types it uses the value
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
before = len(df)
df = df.dropna(subset=["order_date"])
print(f"Dropped {before - len(df)} rows with unparseable dates (pending/unknown/invaild)")
# removed symbols like $ and , from number values
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)
# fixed typos in categories
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)
print("Categories after cleaning:", df["product_category"].nunique())
# cleaned regions. removed spaces and case errors and made blanks unknown instead of blank
df["region"] = df["region"].str.strip().str.title().fillna("Unknown")
# removed wrong place holders giving sale values
print(df["quantity_sold"].describe())
before = len(df)
df = df[~df["quantity_sold"].isin([9999, 0])]
print(f"Dropped {before - len(df)} rows with quantity 9999 or 0")
# filled in missing sale values with the median value
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())
# removed all the duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"Dropped {before - len(df)} duplicate rows.")
print("Cleaned Shape:", df.shape)
# seperated returns from sales
sales = df[df["unit_price"] >= 0].copy()
returns = df[df["unit_price"] < 0].copy()
print(f"Sales rows: {len(sales)}, Returns rows: {len(returns)}")

# Step 3: Derived columns

sales["revenue"] = sales["quantity_sold"] * sales["unit_price"]
sales["month"] = sales["order_date"].dt.month
sales["quarter"] = sales["order_date"].dt.quarter
returns["return_values"] = returns["unit_price"].abs() * returns["quantity_sold"]

# Step 4: Summary

print("\nDescriptive stats (clean sales):")
print(sales.describe())
print("\nRevenue by region:")
print(sales.groupby("region")["revenue"].sum().sort_values(ascending=False))
total_sales = sales["revenue"].sum()
print(f"\nTotal revenue: ${total_sales:,.0f}")

# Step 5: Question 1
# Which product category drives the most revenue, and is that consistent across all four regions?

cat_rev = sales.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
cat_share = cat_rev / total_sales * 100
print("\nQ1: Revenue share by category(%):")
print(cat_share.round(1))
# shareof each regions revenue by category
known = sales[sales["region"] != "Unknown"]
region_share = (
    known.pivot_table(index="product_category", columns="region",
                      values="revenue", aggfunc="sum")
            .pipe(lambda t: t / t.sum() * 100)
            .loc[cat_rev.index]
)
print("\nQ1: Category share of each region's revenue (%):")
print(region_share.round(1))
print("Top category by region:", region_share.idxmax())

plt.figure(figsize=(8, 5))
sns.heatmap(region_share, annot=True, fmt=".0f", cmap="Blues",
            cbar_kws={"label": "% of region's revenue"})
plt.title("Electronics Leads Every Region: Category Share of Regional Revenue")
plt.xlabel("Region")
plt.ylabel("Product Category")
plt.tight_layout()
plt.savefig(BASE / "data" / "q1_category_share_by_region.png", dpi=150, bbox_inches="tight")
plt.show()
# Electronics drove ~41% of revenue and is the #1 category in all 4 regions. Furnature and appliances are the next two at 17% and ~15%

# Step 6: Question 2
# Which categories are returned most often, and what do returns cost?

all_lines = pd.concat([sales, returns])
return_rates = (
    returns.groupby("product_category").size()
    / all_lines.groupby("product_category").size() * 100
).sort_values(ascending=False)
return_costs = returns.groupby("product_category")["return_values"].sum().sort_values(ascending=False)
print("\nQ2: Return rates by category (% of orders lines):")
print(return_rates.round(1))
print("\nQ2: Dollar value of returns by category:")
print(return_costs.round(0))
print(f"Total returns: ${return_costs.sum():,.0f} "
      f"({return_costs.sum() / total_sales * 100:.1f}% of sales revenue)")
print(f"Furniture share of return dollars: {return_costs['Furniture'] / return_costs.sum() * 100:.1f}%")

plt.figure(figsize=(8, 5))
colors = ["#c0392b" if c == return_rates.index[0] else "#7f8c8d" for c in return_rates.index]
plt.bar(return_rates.index, return_rates, color=colors)
plt.title("Furniture Is Returned About 4x More Often Than Any Other Category")
plt.xlabel("Product Category")
plt.ylabel("Returns as % of order lines)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(BASE / "data" / "q2_return_rates_by_category.png", dpi=150, bbox_inches="tight")
plt.show()
# about 11% of furniture orders are returns verses 1.4%-2.7% in other categories

# Step 7: Question 3
# How do Corporate customers differ from Consumers in average order size, and what is driving the gap?
seg = sales.groupby("customer_segment").agg(
    avg_order=("revenue", "mean"),
    median_order=("revenue", "median"),
    avg_unit_price=("unit_price", "mean"),
    avg_quantity=("quantity_sold", "mean"),
    orders=("revenue", "size"),
)
print('\nQ3: Order saze by customer segment:')
print(seg.round(2))
ratio = seg.loc["Corporate", "avg_order"] / seg.loc["Consumer", "avg_order"]
print(f"corporate average order is {ratio:.2f}x the Consumer average")

seg_plot = seg[["avg_order", "median_order"]].rename(
    columns={"avg_order": "Average", "median_order": "Median"}
).sort_values("Average", ascending=False)
ax = seg_plot.plot(kind="bar", figsize=(8, 5), color=["#2c3e50", "#95a5a6"])
ax.set_title("Corporate Orders Are About 2x the Size of Consumer Orders")
ax.set_xlabel("Customer segment")
ax.set_ylabel("Revenue per order line ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(BASE / "charts" / "q3_order_size_by_segment.png", dpi=150, bbox_inches="tight")
plt.show()
# corporate orders average ~$651 vs ~$319 for customers. the gap is caused by quantity not by price because the unit price is about the same
# i ran out of autofill so this game is basically unplayable now

# Step 8: Question 4
# Is there a seasonal pattern in sales? Which months are strongest, and by how much above the annual average?

monthly =  sales.groupby("month")["revenue"].sum()
avg_month = monthly.mean()
pct_vs_avg = (monthly / avg_month - 1) * 100
print("\nQ4: Monthly revenue:")
print(monthly.round(0))
print(f"Average month: ${avg_month:,.0f}")
print("Percent vs. average month:")
print(pct_vs_avg.round(1))
q_share = sales.groupby("quarter")["revenue"].sum() / total_sales * 100
print("Quarter share of annual revenue (%):")
print(q_share.round(1))

month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
plt.figure(figsize=(8, 5))
plt.plot(month_names, monthly.values, marker="o", color="#2c3e50", label="Monthly revenue")
plt.axhline(avg_month, color="#c0392b", linestyle="--", label="Average month")
plt.title("Revenue Climes Through the Year and Peaks in Q4 (Nov-Dec)")
plt.xlabel("Month (2025)")
plt.ylabel("Revenue ($)")
plt.legend()
plt.tight_layout()
plt.savefig(BASE / "charts" / "q4_monthly_revenue.png", dpi=150, bbox_inches="tight")
plt.show()
# dec (216k) and nov (215k) are about 27% above the average month but january is 27% below it

# Step 9: Save clean data

df.to_csv(BASE / "data" / "clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")