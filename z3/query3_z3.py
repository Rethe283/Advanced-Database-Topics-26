import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, year, to_timestamp, regexp_replace, split, transform,
    array_contains, when, count, avg, sum as spark_sum, round as spark_round
)

BASE_DIR = "file:///mnt/c/Users/Admin/student"
PARQUET_DIR = f"{BASE_DIR}/data/parquet"

def run_df(spark, join_strategy="default", sample_frac=None):
    df_user = spark.read.parquet(f"{PARQUET_DIR}/user")
    df_review = spark.read.parquet(f"{PARQUET_DIR}/review")
    df_business = spark.read.parquet(f"{PARQUET_DIR}/business")

    if sample_frac is not None:
        df_user = df_user.sample(withReplacement=False, fraction=sample_frac)
        df_review = df_review.sample(withReplacement=False, fraction=sample_frac)

    # Καθαρισμός χρήστη: έτος εγγραφής + διόρθωση "20,20" -> "2020" στο elite
    users_clean = df_user.select(
        col("user_id"),
        year(to_timestamp(col("yelping_since"))).alias("reg_year"),
        transform(
            split(regexp_replace(col("elite"), r"\b20,20\b", "2020"), ","),
            lambda x: x.try_cast("int")
        ).alias("elite_years")
    )

    rev_slim = df_review.select(
        col("user_id"),
        col("business_id"),
        col("year").alias("rev_year"),
        col("stars").alias("rev_stars")
    )

    bus_slim = df_business.select(
        col("business_id"),
        col("stars").alias("bus_stars")
    )

    # Εφαρμογή join hint μόνο στο review join user (πλευρά users_clean)
    hint_map = {
        "default": "DEFAULT",
        "broadcast": "BROADCAST",
        "merge": "MERGE",
        "shuffle_hash": "SHUFFLE_HASH",
        "nl_explain": "SHUFFLE_REPLICATE_NL",
        "nl_sample": "SHUFFLE_REPLICATE_NL"
    }
    hint_name = hint_map.get(join_strategy)
    users_for_join = users_clean.hint(hint_name)

    # (α)-(δ): Inner join review, user και business
    rev_user_join = rev_slim.join(users_for_join, on="user_id", how="inner")
    print(f"\n--- EXPLAIN 1: INNER JOIN (review user) [{join_strategy.upper()}] ---")
    rev_user_join.explain(mode="formatted")
    
    joined = rev_user_join.join(bus_slim, on="business_id", how="inner")

    agg_reviews = joined.groupBy("reg_year").agg(
        count("*").alias("review_count"),
        spark_round(avg("rev_stars"), 3).alias("avg_stars"),
        spark_round(avg(col("rev_stars") - col("bus_stars")), 3).alias("avg_strictness"),
        spark_round(
            (spark_sum(when(array_contains(col("elite_years"), col("rev_year")), 1).otherwise(0)) * 100.0) / count("*"),
            2
        ).alias("pct_elite_reviews")
    )

    # (ε): Left anti-join χρηστών χωρίς καμία κριτική στο review
    rev_ids_for_anti = rev_slim.select("user_id").hint(hint_name)
    
    anti_join_df = users_clean.join(rev_ids_for_anti, on="user_id", how="left_anti")

    print(f"\n--- EXPLAIN 2: LEFT ANTI-JOIN (user review) [{join_strategy.upper()}] ---")
    anti_join_df.explain(mode="formatted")

    inactive_users = anti_join_df.groupBy("reg_year").agg(
        count("user_id").alias("users_no_reviews")
    )

    res = agg_reviews.join(inactive_users, on="reg_year", how="full_outer") \
        .fillna(0, subset=["review_count", "users_no_reviews"]) \
        .orderBy("reg_year")

    return res

def run_sql(spark, join_strategy="default"):
    spark.read.parquet(f"{PARQUET_DIR}/user").createOrReplaceTempView("user")
    spark.read.parquet(f"{PARQUET_DIR}/review").createOrReplaceTempView("review")
    spark.read.parquet(f"{PARQUET_DIR}/business").createOrReplaceTempView("business")
    
    spark.sql("""
        CREATE OR REPLACE TEMP VIEW users_clean AS
        SELECT
            user_id,
            YEAR(TO_TIMESTAMP(yelping_since)) AS reg_year,
            TRANSFORM(
                SPLIT(REGEXP_REPLACE(elite, '\\\\b20,20\\\\b', '2020'), ','),
                x -> TRY_CAST(x AS INT)
            ) AS elite_years
        FROM user
    """)
    
    hint_inner = {
        "broadcast": "/*+ BROADCAST(u) */",
        "merge": "/*+ MERGE(u) */",
        "shuffle_hash": "/*+ SHUFFLE_HASH(u) */",
        "nl_explain": "/*+ SHUFFLE_REPLICATE_NL(u) */"
    }.get(join_strategy, "")
    
    hint_anti = {
        "broadcast": "/*+ BROADCAST(r) */",
        "merge": "/*+ MERGE(r) */",
        "shuffle_hash": "/*+ SHUFFLE_HASH(r) */"
    }.get(join_strategy, "")
    
    print(f"\n--- EXPLAIN 1 (SQL): INNER JOIN (review user) [{join_strategy.upper()}] ---")
    spark.sql(f"""
        SELECT {hint_inner} r.user_id, r.business_id, r.year, r.stars, u.reg_year, u.elite_years
        FROM review r
        INNER JOIN users_clean u ON r.user_id = u.user_id
    """).explain(mode="formatted")
    
    # 2. explain για το left_anti join του (ε)
    print(f"\n--- EXPLAIN 2 (SQL): LEFT ANTI-JOIN (user review) [{join_strategy.upper()}] ---")
    spark.sql(f"""
        SELECT {hint_anti} u.user_id, u.reg_year
        FROM users_clean u
        LEFT ANTI JOIN review r ON u.user_id = r.user_id
    """).explain(mode="formatted")

    query = f"""
        WITH rev_metrics AS (
            SELECT {hint_inner}
                u.reg_year,
                COUNT(*) AS review_count,
                ROUND(AVG(r.stars), 3) AS avg_stars,
                ROUND(AVG(r.stars - b.stars), 3) AS avg_strictness,
                ROUND(
                    SUM(CASE WHEN ARRAY_CONTAINS(u.elite_years, r.year) THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
                    2
                ) AS pct_elite_reviews
            FROM review r
            INNER JOIN users_clean u ON r.user_id = u.user_id
            INNER JOIN business b ON r.business_id = b.business_id
            GROUP BY u.reg_year
        ),
        inactive_users AS (
            SELECT {hint_anti}
                u.reg_year,
                COUNT(u.user_id) AS users_no_reviews
            FROM users_clean u
            LEFT ANTI JOIN review r ON u.user_id = r.user_id
            GROUP BY u.reg_year
        )
        SELECT
            COALESCE(rm.reg_year, iu.reg_year) AS reg_year,
            COALESCE(rm.review_count, 0) AS review_count,
            rm.avg_stars,
            rm.avg_strictness,
            rm.pct_elite_reviews,
            COALESCE(iu.users_no_reviews, 0) AS users_no_reviews
        FROM rev_metrics rm
        FULL OUTER JOIN inactive_users iu ON rm.reg_year = iu.reg_year
        ORDER BY reg_year ASC
    """
    return spark.sql(query)

def main():
    if len(sys.argv) < 4:
        print("Χρήση: spark-submit query3.py [df|sql] [default|broadcast|merge|shuffle_hash|nl_explain|nl_sample] [aqe_on|aqe_off]")
        sys.exit(1)

    api = sys.argv[1].lower()
    strategy = sys.argv[2].lower()
    aqe_mode = sys.argv[3].lower()

    if api not in ("df", "sql"):
        raise ValueError("1ο όρισμα: df ή sql")
    if strategy not in ("default", "broadcast", "merge", "shuffle_hash", "nl_explain", "nl_sample"):
        raise ValueError("2ο όρισμα: default, broadcast, merge, shuffle_hash, nl_explain, nl_sample")
    if aqe_mode not in ("aqe_on", "aqe_off"):
        raise ValueError("3ο όρισμα: aqe_on ή aqe_off")

    aqe_enabled = "true" if aqe_mode == "aqe_on" else "false"

    spark = SparkSession.builder \
        .appName(f"Query3_{api}_{strategy}_{aqe_mode}") \
        .config("spark.sql.adaptive.enabled", aqe_enabled) \
        .getOrCreate()

    try:
        if strategy == "nl_explain":
            if api != "df":
                raise ValueError("Το nl_explain υποστηρίζεται στο df mode")
            res = run_df(spark, "nl_explain")
            print(f"\n--- EXPLAIN QUERY 3 ({api.upper()} | NL_EXPLAIN | {aqe_mode.upper()}) ---")
            res.explain(mode="formatted")
            return

        if strategy == "nl_sample":
            t0 = time.perf_counter()
            res = run_df(spark, "nl_sample", sample_frac=0.001)
            res.explain(mode="formatted")
            rows = res.collect()
            t1 = time.perf_counter()
            print(f"\n[QUERY 3 - DF | NL_SAMPLE 0.1% | {aqe_mode.upper()}] Time: {t1 - t0:.3f} sec")
            return

        t0 = time.perf_counter()
        print(f"\n--- QUERY 3 ({api.upper()} | {strategy.upper()} | {aqe_mode.upper()}) ---")
        
        if api == "df":
            res = run_df(spark, strategy)
        else:
            res = run_sql(spark, strategy)

        #print(f"\n--- EXPLAIN QUERY 3 ({api.upper()} | {strategy.upper()} | {aqe_mode.upper()}) ---")
        #res.explain(mode="formatted")

        rows = res.collect()
        t1 = time.perf_counter()

        print(f"\n[QUERY 3 - {api.upper()} | {strategy.upper()} | {aqe_mode.upper()}] Wall-clock time: {t1 - t0:.3f} sec")
        for r in rows:
            print(r)
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
