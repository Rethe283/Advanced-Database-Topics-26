import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, split, transform, trim, array_contains,
    radians, sin, cos, asin, sqrt, pow as spark_pow,
    avg, count, desc, row_number, corr, round as spark_round
)
from pyspark.sql.window import Window

BASE_DIR = "file:///mnt/c/Users/Admin/student"
PARQUET_BUSINESS = f"{BASE_DIR}/data/parquet/business"


def haversine_expr(lat1, lon1, lat2, lon2):
    r_km = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    phi1 = radians(lat1)
    phi2 = radians(lat2)
    a = (
        spark_pow(sin(dlat / 2.0), 2)
        + cos(phi1) * cos(phi2) * spark_pow(sin(dlon / 2.0), 2)
    )
    return 2.0 * r_km * asin(sqrt(a))


def get_pa_restaurants(spark):
    df_bus = spark.read.parquet(PARQUET_BUSINESS)
    return (
        df_bus.filter(
            (col("state") == "PA")
            & (col("is_open") == 1)
            & col("categories").isNotNull()
            & col("latitude").isNotNull()
            & col("longitude").isNotNull()
            & array_contains(
                transform(split(col("categories"), ","), lambda c: trim(c)),
                "Restaurants",
            )
        )
        .select(
            col("business_id"),
            col("postal_code"),
            col("latitude"),
            col("longitude"),
            col("stars"),
        )
    )


def run_without_nearest_by(spark):
    pa = get_pa_restaurants(spark)
    q = pa.alias("q")
    t = pa.alias("t")

    pairs = (
        q.join(t, col("q.business_id") != col("t.business_id"), how="inner")
        .select(
            col("q.business_id").alias("business_id"),
            col("q.postal_code").alias("postal_code"),
            col("q.stars").alias("stars"),
            col("t.business_id").alias("neighbor_id"),
            col("t.stars").alias("neighbor_stars"),
            haversine_expr(
                col("q.latitude"),
                col("q.longitude"),
                col("t.latitude"),
                col("t.longitude"),
            ).alias("dist_km"),
        )
    )

    w = Window.partitionBy("business_id").orderBy("dist_km", "neighbor_id")
    return pairs.withColumn("rn", row_number().over(w)).filter(col("rn") <= 5)


def run_with_nearest_by(spark):
    pa = get_pa_restaurants(spark)
    q = pa.alias("q")
    t = pa.alias("t")

    dist_col = haversine_expr(
        col("q.latitude"),
        col("q.longitude"),
        col("t.latitude"),
        col("t.longitude"),
    )

    raw_nb = (
        q.nearestByJoin(t, dist_col, 6, "exact", "distance")
        .filter(col("q.business_id") != col("t.business_id"))
        .select(
            col("q.business_id").alias("business_id"),
            col("q.postal_code").alias("postal_code"),
            col("q.stars").alias("stars"),
            col("t.business_id").alias("neighbor_id"),
            col("t.stars").alias("neighbor_stars"),
            dist_col.alias("dist_km"),
        )
    )

    w_nb = Window.partitionBy("business_id").orderBy("dist_km", "neighbor_id")
    return raw_nb.withColumn("rn", row_number().over(w_nb)).filter(col("rn") <= 5)


def build_outputs(top5):
    per_rest = top5.groupBy("business_id", "postal_code", "stars").agg(
        avg("dist_km").alias("nb_avg_dist_km"),
        avg("neighbor_stars").alias("nb_avg_stars"),
    )

    by_zip = (
        per_rest.groupBy("postal_code")
        .agg(
            count("*").alias("#"),
            spark_round(avg("nb_avg_dist_km"), 3).alias("avg_nb_distance_km"),
            spark_round(avg("stars"), 2).alias("avg_stars"),
            spark_round(avg("nb_avg_stars"), 2).alias("avg_nb_stars"),
        )
        .orderBy(desc("#"), col("postal_code").asc())
    )

    pearson_df = per_rest.select(corr("stars", "nb_avg_stars").alias("pearson_r"))
    return by_zip, pearson_df


def main():
    if len(sys.argv) < 2:
        print("Χρήση: spark-submit query4_z4.py [no_nb|nb]")
        sys.exit(1)

    mode = sys.argv[1].lower()
    spark = (
        SparkSession.builder
        .appName(f"Query4_{mode.upper()}")
        .getOrCreate()
    )

    try:
        t0 = time.perf_counter()

        if mode == "no_nb":
            top5 = run_without_nearest_by(spark)
        elif mode == "nb":
            top5 = run_with_nearest_by(spark)
        else:
            raise ValueError("Άγνωστο mode. Επιλογές: no_nb, nb")

        by_zip, pearson_df = build_outputs(top5)

        print(f"\n--- EXPLAIN QUERY 4 ({mode.upper()}) - BY POSTAL CODE ---")
        by_zip.explain(mode="formatted")

        print(f"\n--- EXPLAIN QUERY 4 ({mode.upper()}) - PEARSON ---")
        pearson_df.explain(mode="formatted")

        zip_rows = by_zip.collect()
        pearson_val = pearson_df.collect()[0]["pearson_r"]
        t1 = time.perf_counter()

        print(
            f"\n[QUERY 4 - {mode.upper()}] Wall-clock time: {t1 - t0:.3f} sec "
            f"| Postal codes: {len(zip_rows)} | Pearson r: {pearson_val:.6f}"
        )
        for r in zip_rows[:20]:
            print(r)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
