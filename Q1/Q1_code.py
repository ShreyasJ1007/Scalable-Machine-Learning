"""
Q1: Log Mining and Analysis - acr25sj

NASA July 1995 access log analysis (Solutions for Tasks A-D)
"""


from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType

import matplotlib
#need Agg backend on HPC compute nodes
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


#Spark Session
spark = SparkSession.builder \
    .master("local[4]") \
    .appName("Q1  Log Mining and Analysis") \
    .config("spark.local.dir", "/mnt/parscratch/users/acr25sj") \
    .getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("WARN")

OUTPUT_DIR = "./Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

#Load Data 
DATA_PATH = "./Data/NASA_access_log_Jul95"
print(f"Reading log file from: {DATA_PATH}")
logs_raw = spark.read.text(DATA_PATH).cache()
n_total = logs_raw.count()
print(f"Total log lines: {n_total}")
logs_raw.show(5, truncate=False)

# Parse host, day, hour out of each log line
#format : host -- [DD/Mon/YYY:HH:MM:SS -0400] 
# "Method path HTTP/1.0" status size
parsed = logs_raw.select(
    F.regexp_extract("value", r"^(\S+)", 1).alias("host"),
    F.regexp_extract("value", r"\[(\d{2})/\w{3}/\d{4}:(\d{2}):\d{2}:\d{2}", 1).alias("day_str"),
    F.regexp_extract("value", r"\[(\d{2})/\w{3}/\d{4}:(\d{2}):\d{2}:\d{2}", 2).alias("hour_str"),
)

parsed = parsed \
    .filter((F.col("host") != "") & (F.col("day_str") != "") & (F.col("hour_str") != "")) \
    .withColumn("day", F.col("day_str").cast(IntegerType())) \
    .withColumn("hour", F.col("hour_str").cast(IntegerType())) \
    .drop("day_str", "hour_str")
parsed = parsed.cache()
print(f"Parsed rows (non-empty host): {parsed.count()}")
parsed.show(5, truncate=False)


# TASK A. Sector totals (".ac.uk", ".co.uk", ".gov.uk")
print("\n -- TASK A: Sector totals -- ")

sectors = [(".ac.uk", "UK academic"), (".co.uk", "UK company"), (".gov.uk", "UK government")]
A_rows = []
sector_dfs = {}
for suffix, name in sectors:
    df = parsed.filter(F.col("host").endswith(suffix)).cache()
    total_requests = df.count()
    unique_hosts = df.select("host").distinct().count()
    A_rows.append({"Sector": suffix, "Total Requests": total_requests, "Unique Hosts": unique_hosts})
    sector_dfs[suffix] = df
    print(f"  {name} ({suffix})  total_requests={total_requests}  unique_hosts={unique_hosts}")

A_df = pd.DataFrame(A_rows)
A_df.to_csv(f"{OUTPUT_DIR}/Q1_A_sector_stats.csv", index=False)
print(A_df.to_string(index=False))


# TASK B : UK Academic institutions vs Sheffield
print("\n -- TASK B: UK academic institutions vs Sheffield -- ")

#extract institution domain,("shef.ac.uk")
ac_uk = sector_dfs[".ac.uk"].withColumn(
    "institution", F.regexp_extract("host", r"([^.]+\.ac\.uk)$", 1)
).filter(F.col("institution") != "")

inst_counts = ac_uk.groupBy("institution").count() \
    .orderBy(F.desc("count")) \
    .cache()

print(f"Distinct UK academic institutions: {inst_counts.count()}")
inst_counts.show(15, truncate=False)


shef_row = inst_counts.filter(F.col("institution") == "shef.ac.uk").collect()
shef_n = shef_row[0]["count"] if shef_row else 0
print(f"Sheffield (shef.ac.uk): {shef_n} requests")

more_than_shef = inst_counts.filter(F.col("count") > shef_n).orderBy(F.desc("count"))
print(f"Institutions with more requests than Sheffield: {more_than_shef.count()}")

more_than_shef_pdf = more_than_shef.toPandas()
more_than_shef_pdf.columns = ["institution", "requests"]
more_than_shef_pdf.to_csv(f"{OUTPUT_DIR}/Q1_B_institutions_more_than_sheffield.csv", index=False)
print(more_than_shef_pdf.to_string(index=False))


# TASK C : Top 9 UK companies + Others
print("\n -- TASK C: Top 9 UK companies + Others -- ")


co_uk = sector_dfs[".co.uk"].withColumn(
    "company", F.regexp_extract("host", r"([^.]+\.co\.uk)$", 1)
).filter(F.col("company") != "")

co_counts = co_uk.groupBy("company").count() \
    .orderBy(F.desc("count")) \
    .cache()

print(f"Distinct UK company institutions: {co_counts.count()}")
co_counts.show(15, truncate=False)


total_co_requests = co_counts.agg(F.sum("count")).collect()[0][0]
top9_pdf = co_counts.limit(9).toPandas()
others_count = int(total_co_requests - top9_pdf["count"].sum())

top9_plus_others = pd.concat(
    [top9_pdf, pd.DataFrame({"company": ["Others"], "count": [others_count]})],
    ignore_index=True,
)
top9_plus_others.to_csv(f"{OUTPUT_DIR}/Q1_C_top9_uk_companies.csv", index=False)
print("\nTop 9 UK companies + Others:")
print(top9_plus_others.to_string(index=False))


#Bar Graph - "Others" in grey to set it apart
fig, ax = plt.subplots(figsize=(11, 6))
bar_colors = ["#1f77b4"] * 9 + ["#888888"]
bars = ax.bar(top9_plus_others["company"], top9_plus_others["count"], color=bar_colors)
ax.set_xlabel("UK company domain (.co.uk)")
ax.set_ylabel("Number of requests")
ax.set_title("Top 9 UK companies by number of requests, with all other .co.uk hosts grouped as 'Others'")
plt.xticks(rotation=35, ha="right")
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h, f"{int(h):,}",
            ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/Q1_C_top_uk_companies.png", dpi=150)
plt.close()
print(f"Saved: {OUTPUT_DIR}/Q1_C_top_uk_companies.png")


# TASK D - Three Heatmaps 
print("\n -- TASK D: Heatmaps ---")

def build_heatmap_matrix(df):
    """Returns numpy matrix with 24 rows(hours) X  28 cols(days)"""
    counts = df.groupBy("day", "hour").count().toPandas()
    counts = counts[(counts["day"].between(1, 28)) & (counts["hour"].between(0, 23))]
    mat = np.zeros((24, 28), dtype=int)
    for _, r in counts.iterrows():
        mat[int(r["hour"]), int(r["day"]) - 1] = int(r["count"])
    return mat


def plot_heatmap(mat, title, filename):
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(mat,aspect="auto",origin="lower", cmap="viridis")
    ax.set_xticks(range(28))
    ax.set_xticklabels([str(d + 1) for d in range(28)])
    ax.set_yticks(range(24))
    ax.set_yticklabels([str(h) for h in range(24)])
    ax.set_xlabel("Day of month (July 1995)")
    ax.set_ylabel("Hour of day (0-23)")
    ax.set_title(title)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Number of requests")
    plt.tight_layout()
    plt.savefig(filename,dpi=150)
    plt.close()
    print(f"Saved: {filename}")


#D1 - most active (.ac.uk)
top_ac_row = inst_counts.first()

top_ac_domain = top_ac_row["institution"]
print(f"\nD1 --  {top_ac_domain} ({top_ac_row['count']} requests)")
d1_df = ac_uk.filter(F.col("institution") == top_ac_domain)
mat_d1 = build_heatmap_matrix(d1_df)
plot_heatmap(
    mat_d1,
    f"Access heatmap - {top_ac_domain} (top (.ac.uk) institution, July 1995)",
    f"{OUTPUT_DIR}/Q1_D1_heatmap_ac_{top_ac_domain.replace('.', '_')}.png",
)

#D2 - most active (.co.uk)
top_co_row = co_counts.first()
top_co_domain = top_co_row["company"]
print(f"D2 -- {top_co_domain} ({top_co_row['count']} requests)")
d2_df = co_uk.filter(F.col("company") == top_co_domain)
mat_d2 = build_heatmap_matrix(d2_df)
plot_heatmap(
    mat_d2,
    f"Access heatmap - {top_co_domain} (top (.co.uk) company, July 1995)",
    f"{OUTPUT_DIR}/Q1_D2_heatmap_co_{top_co_domain.replace('.', '_')}.png",
)

# D3 - all gov.uk combined
gov_uk = sector_dfs[".gov.uk"]
print(f"D3 -- All (.gov.uk): {gov_uk.count()} requests")
mat_d3 = build_heatmap_matrix(gov_uk)
plot_heatmap(
    mat_d3,
    "Access heatmap - all (.gov.uk), July 1995",
    f"{OUTPUT_DIR}/Q1_D3_heatmap_gov_uk.png",
)


print("\nQ1 -- done")

spark.stop()
