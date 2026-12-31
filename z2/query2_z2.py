import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, split, explode, trim, count, avg, when,
    desc, row_number, round as spark_round
)
from pyspark.sql.window import Window

BASE_DIR = "file:///mnt/c/Users/Admin/student"
PARQUET_DIR = f"{BASE_DIR}/data/parquet"

def run_df(spark):
    df_business = spark.read.parquet(f"{PARQUET_DIR}/business")
    df_review = spark.read.parquet(f"{PARQUET_DIR}/review")

    # Πολιτείες με >= 1.000 επιχειρήσεις
    valid_states = df_business.filter(col("state").isNotNull()) \
        .groupBy("state") \
        .agg(count("business_id").alias("bus_count")) \
        .filter(col("bus_count") >= 1000) \
        .select("state")

    # Φιλτράρισμα επιχειρήσεων στις έγκυρες πολιτείες & explode των κατηγοριών
    bus_exploded = df_business.join(valid_states, on="state", how="inner") \
        .filter(col("categories").isNotNull()) \
        .select(
            col("business_id"),
            col("state"),
            explode(split(col("categories"), ",")).alias("raw_cat")
        ).withColumn("category", trim(col("raw_cat"))) \
        .filter(col("category") != "")

    # Join με τις κριτικές
    rev_slim = df_review.select("business_id", "stars")

    cat_stats = bus_exploded.join(rev_slim, on="business_id", how="inner") \
        .groupBy("state", "category") \
        .agg(
            count("*").alias("review_count"),
            spark_round(avg("stars"), 2).alias("avg_stars"),
            spark_round(
                (count(when(col("stars") == 5.0, 1)) * 100.0) / count("*"), 1
            ).alias("pct_5_stars")
        ).filter(col("review_count") >= 500)

    # Top-3 κατηγορίες ανά πολιτεία (φθίνουσα avg_stars, ισοβαθμία -> review_count DESC)
    w_state = Window.partitionBy("state").orderBy(desc("avg_stars"), desc("review_count"))

    res = cat_stats.withColumn("rn", row_number().over(w_state)) \
        .filter(col("rn") <= 3) \
        .select(
            col("state"),
            col("category"),
            col("review_count").alias("#"),
            col("avg_stars"),
            col("pct_5_stars").alias("% 5*")
        ).orderBy("state", desc("avg_stars"), desc("#"))

    return res

def run_sql(spark):
    spark.read.parquet(f"{PARQUET_DIR}/business").createOrReplaceTempView("business")
    spark.read.parquet(f"{PARQUET_DIR}/review").createOrReplaceTempView("review")

    query = """
        WITH valid_states AS (
            SELECT state
            FROM business
            WHERE state IS NOT NULL
            GROUP BY state
            HAVING COUNT(business_id) >= 1000
        ),
        bus_categories AS (
            SELECT
                b.business_id,
                b.state,
                TRIM(cat) AS category
            FROM business b
            INNER JOIN valid_states vs ON b.state = vs.state
            LATERAL VIEW EXPLODE(SPLIT(b.categories, ',')) t AS cat
            WHERE b.categories IS NOT NULL
              AND TRIM(cat) != ''
        ),
        cat_agg AS (
            SELECT
                bc.state,
                bc.category,
                COUNT(*) AS review_count,
                ROUND(AVG(r.stars), 2) AS avg_stars,
                ROUND(SUM(CASE WHEN r.stars = 5.0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS pct_5_stars
            FROM bus_categories bc
            INNER JOIN review r ON bc.business_id = r.business_id
            GROUP BY bc.state, bc.category
            HAVING COUNT(*) >= 500
        ),
        ranked AS (
            SELECT
                state,
                category,
                review_count,
                avg_stars,
                pct_5_stars,
                ROW_NUMBER() OVER (
                    PARTITION BY state
                    ORDER BY avg_stars DESC, review_count DESC
                ) AS rn
            FROM cat_agg
        )
        SELECT
            state,
            category,
            review_count AS `#`,
            avg_stars,
            pct_5_stars AS `% 5*`
        FROM ranked
        WHERE rn <= 3
        ORDER BY state ASC, avg_stars DESC, `#` DESC
    """
    return spark.sql(query)

def main():
    if len(sys.argv) < 2:
        print("Χρήση: spark-submit query2.py [df|sql]")
        sys.exit(1)

    mode = sys.argv[1].lower()
    spark = SparkSession.builder \
        .appName(f"Query2_{mode.upper()}") \
        .getOrCreate()

    try:
        t0 = time.perf_counter()

        if mode == "df":
            res_df = run_df(spark)
        elif mode == "sql":
            res_df = run_sql(spark)
        else:
            raise ValueError("Επιλογές: df ή sql")

        print(f"\n--- EXPLAIN QUERY 2 ({mode.upper()}) ---")
        res_df.explain(mode="formatted")

        rows = res_df.collect()
        t1 = time.perf_counter()

        print(f"\n[QUERY 2 - {mode.upper()}] Wall-clock time: {t1 - t0:.3f} sec | Total rows: {len(rows)}")
        for r in rows:
            print(r)
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
