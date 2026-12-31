import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, length, when, count, avg, sum as spark_sum, desc, round as spark_round
)
from pyspark.sql.window import Window

BASE_DIR = "file:///mnt/c/Users/Admin/student"
PARQUET_REVIEW = f"{BASE_DIR}/data/parquet/review"

def run_df(spark, use_cache=False):
    df_review = spark.read.parquet(PARQUET_REVIEW)

    # Φιλτράρισμα κριτικών 2015-2021, με useful >= 1 και υπολογισμός κατηγορίας μήκους
    filtered = df_review.filter(
        (col("year").between(2015, 2021)) & (col("useful") >= 1)
    ).select(
        col("year"),
        col("stars"),
        col("useful"),
        when(length(col("text")) < 250, "Σύντομη")
        .when(length(col("text")) < 750, "Μεσαία")
        .when(length(col("text")) < 2000, "Εκτενής")
        .otherwise("Πολύ εκτενής")
        .alias("length_category")
    )

    if use_cache:
        filtered.cache()

    # (α): Κατηγορίες μήκους σε φθίνουσα σειρά μέσου useful με πλήθος κριτικών, μέση βαθμολογία και μέσο αριθμό useful ανά κατηγορία
    res_a = filtered.groupBy("length_category").agg(
        count("*").alias("review_count"),
        avg("stars").alias("avg_stars"),
        avg("useful").alias("avg_useful")
    ).orderBy(desc("avg_useful"))

    # (β): Ποσοστό (%) κριτικών ανά έτος και ανά κατηγορία μήκους
    w_year = Window.partitionBy("year")
    res_b = filtered.groupBy("year", "length_category").agg(
        count("*").alias("cat_count")
    ).withColumn(
        "year_total", spark_sum("cat_count").over(w_year)
    ).withColumn(
        "percentage", spark_round((col("cat_count") / col("year_total")) * 100.0, 2)
    ).orderBy("year", "length_category")

    return filtered, res_a, res_b

def run_sql(spark, use_cache=False):
    spark.read.parquet(PARQUET_REVIEW).createOrReplaceTempView("review")

    filtered_sql = """
        SELECT
            year,
            stars,
            useful,
            CASE
                WHEN length(text) < 250 THEN 'Σύντομη'
                WHEN length(text) < 750 THEN 'Μεσαία'
                WHEN length(text) < 2000 THEN 'Εκτενής'
                ELSE 'Πολύ εκτενής'
            END AS length_category
        FROM review
        WHERE year BETWEEN 2015 AND 2021
          AND useful >= 1
    """
    filtered = spark.sql(filtered_sql)
    filtered.createOrReplaceTempView("filtered_reviews")

    if use_cache:
        spark.catalog.cacheTable("filtered_reviews")

    # (α)
    res_a = spark.sql("""
        SELECT
            length_category,
            COUNT(*) AS review_count,
            AVG(stars) AS avg_stars,
            AVG(useful) AS avg_useful
        FROM filtered_reviews
        GROUP BY length_category
        ORDER BY avg_useful DESC
    """)

    # (β)
    res_b = spark.sql("""
        SELECT
            year,
            length_category,
            COUNT(*) AS cat_count,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (PARTITION BY year), 2) AS percentage
        FROM filtered_reviews
        GROUP BY year, length_category
        ORDER BY year, length_category
    """)

    return filtered, res_a, res_b

def run_cache_full(spark):
    # Δοκιμή cache ολόκληρου του πίνακα κριτικών (μαζί με το text)
    df_full = spark.read.parquet(PARQUET_REVIEW)
    df_full.cache()
    # Υλοποίηση ενός full scan για να φορτωθεί στη μνήμη
    df_full.write.format("noop").mode("overwrite").save()
    return df_full

def main():
    if len(sys.argv) < 2:
        print("Χρήση: spark-submit query1_z1.py [df|sql|df_cache|sql_cache|cache_full]")
        sys.exit(1)

    mode = sys.argv[1].lower()
    spark = SparkSession.builder \
        .appName(f"Query1_{mode}") \
        .getOrCreate()

    try:
        if mode == "cache_full":
            t0 = time.perf_counter()
            df_full = run_cache_full(spark)
            t1 = time.perf_counter()
            print(f"\n[CACHE_FULL] Time: {t1 - t0:.3f} sec")
            #df_full.unpersist()
            return

        use_cache = mode.endswith("_cache")
        api = mode.replace("_cache", "")

        t_start = time.perf_counter()

        if api == "df":
            filtered, res_a, res_b = run_df(spark, use_cache=use_cache)
        elif api == "sql":
            filtered, res_a, res_b = run_sql(spark, use_cache=use_cache)
        else:
            raise ValueError("Άγνωστο mode. Επιλογές: df, sql, df_cache, sql_cache, cache_full")

        # Εκτύπωση explain() για τα (α) και (β)
        print(f"\n--- EXPLAIN QUERY 1(a) [{mode.upper()}] ---")
        res_a.explain(mode="formatted")
        print(f"\n--- EXPLAIN QUERY 1(b) [{mode.upper()}] ---")
        res_b.explain(mode="formatted")

        # Διαδοχική εκτέλεση (α) και (β) με collect()
        t_a0 = time.perf_counter()
        rows_a = res_a.collect()
        t_a1 = time.perf_counter()

        t_b0 = time.perf_counter()
        rows_b = res_b.collect()
        t_b1 = time.perf_counter()

        t_end = time.perf_counter()

        print(f"\n[{mode.upper()}] Χρόνος (α): {t_a1 - t_a0:.3f}s | Χρόνος (β): {t_b1 - t_b0:.3f}s | Συνολικός: {t_end - t_start:.3f}s")
        print("\nΑποτελέσματα (α):")
        for r in rows_a:
            print(r)
        print("\nΑποτελέσματα (β):")
        for r in rows_b:
            print(r)

        '''if use_cache:
            if api == "sql":
                spark.catalog.uncacheTable("filtered_reviews")
            else:
                filtered.unpersist()'''

    finally:
        spark.stop()

if __name__ == "__main__":
    main()