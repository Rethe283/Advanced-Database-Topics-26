import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, split, transform, trim, array_contains,
    try_variant_get,
    when, sum as spark_sum, avg, count, corr,
    desc, asc, lit
)

BASE_DIR = "file:///mnt/c/Users/Admin/student"
PARQUET_DIR = f"{BASE_DIR}/data/parquet"


def parse_weekly_hours(spark, df_restaurants):
    exploded = (
        df_restaurants.lateralJoin(
            spark.tvf.variant_explode(col("hours").outer())
        )
        .select(
            col("business_id"),
            col("value").try_cast("string").alias("range_str"),
        )
        .filter(col("range_str").isNotNull() & col("range_str").contains("-"))
    )

    parts = exploded.select(
        col("business_id"),
        split(col("range_str"), "-").alias("bounds"),
    ).filter(
        col("bounds").getItem(0).isNotNull()
        & col("bounds").getItem(1).isNotNull()
    )

    hm = parts.select(
        col("business_id"),
        split(trim(col("bounds").getItem(0)), ":").alias("open_hm"),
        split(trim(col("bounds").getItem(1)), ":").alias("close_hm"),
    )

    minutes = hm.select(
        col("business_id"),
        (
            col("open_hm").getItem(0).try_cast("int") * 60
            + col("open_hm").getItem(1).try_cast("int")
        ).alias("open_min"),
        (
            col("close_hm").getItem(0).try_cast("int") * 60
            + col("close_hm").getItem(1).try_cast("int")
        ).alias("close_min"),
    ).filter(col("open_min").isNotNull() & col("close_min").isNotNull())

    daily_hours = minutes.withColumn(
        "hours_open",
        when(
            col("close_min") <= col("open_min"),
            (col("close_min") + 1440 - col("open_min")) / 60.0,
        ).otherwise((col("close_min") - col("open_min")) / 60.0),
    )

    return daily_hours.groupBy("business_id").agg(
        spark_sum("hours_open").alias("weekly_hours")
    )


def correlations_for(df_subset, group_label):
    return df_subset.agg(
        lit(group_label).alias("group"),
        corr("median_household_income", "density_per_1000").alias("corr_a_density"),
        corr("median_household_income", "avg_price_range").alias("corr_b_price"),
        corr("median_household_income", "avg_weekly_hours").alias("corr_c_hours"),
        corr("median_household_income", "avg_review_stars_17_19").alias("corr_d_stars"),
    )


def build_query5(spark):
    df_bus = spark.read.parquet(f"{PARQUET_DIR}/business")
    df_rev = spark.read.parquet(f"{PARQUET_DIR}/review")
    df_acs = spark.read.parquet(f"{PARQUET_DIR}/acs_zcta")

    acs_valid = df_acs.filter(
        col("zcta").isNotNull()
        & col("median_household_income").isNotNull()
        & col("population").isNotNull()
        & (col("median_household_income") >= 0)
        & (col("population") > 0)
    ).select(
        col("zcta"),
        col("median_household_income"),
        col("population"),
    )

    open_restaurants = (
        df_bus.filter(
            (col("is_open") == 1)
            & col("categories").isNotNull()
            & array_contains(
                transform(split(col("categories"), ","), lambda c: trim(c)),
                "Restaurants",
            )
        )
        .withColumn(
            "raw_price",
            try_variant_get(
                col("attributes"), "$.RestaurantsPriceRange2", "string"
            ).try_cast("int"),
        )
        .withColumn(
            "price_range",
            when(col("raw_price").between(1, 4), col("raw_price")),
        )
        .select(
            col("business_id"),
            trim(col("postal_code")).alias("postal_code"),
            col("price_range"),
            col("hours"),
        )
    )

    weekly_hours_df = parse_weekly_hours(
        spark, open_restaurants.select("business_id", "hours")
    )

    rest_with_acs = (
        open_restaurants.drop("hours")
        .join(
            acs_valid,
            open_restaurants["postal_code"] == acs_valid["zcta"],
            how="inner",
        )
        .join(weekly_hours_df, on="business_id", how="left")
    )

    zip_base = (
        rest_with_acs.groupBy("zcta", "median_household_income", "population")
        .agg(
            count("business_id").alias("open_rest_count"),
            avg("price_range").alias("avg_price_range"),
            avg("weekly_hours").alias("avg_weekly_hours"),
        )
        .filter(col("open_rest_count") >= 20)
        .withColumn(
            "density_per_1000",
            (col("open_rest_count") * 1000.0) / col("population"),
        )
    )

    rev_17_19 = df_rev.filter(col("year").between(2017, 2019)).select(
        col("business_id"),
        col("stars"),
    )

    zip_reviews = (
        rest_with_acs.select("business_id", "zcta")
        .join(rev_17_19, on="business_id", how="inner")
        .groupBy("zcta")
        .agg(avg("stars").alias("avg_review_stars_17_19"))
    )

    zip_metrics = zip_base.join(zip_reviews, on="zcta", how="left").select(
        "zcta",
        "median_household_income",
        "density_per_1000",
        "avg_price_range",
        "avg_weekly_hours",
        "avg_review_stars_17_19",
    )

    top10 = zip_metrics.orderBy(desc("median_household_income"), asc("zcta")).limit(10)
    bot10 = zip_metrics.orderBy(asc("median_household_income"), asc("zcta")).limit(10)

    final_df = (
        correlations_for(zip_metrics, "ALL")
        .unionByName(correlations_for(top10, "TOP_10"))
        .unionByName(correlations_for(bot10, "BOTTOM_10"))
    )

    return df_bus, df_acs, acs_valid, final_df


def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "run"
    spark = SparkSession.builder.appName(f"Query5_{mode.upper()}").getOrCreate()

    try:
        df_bus, df_acs, acs_valid, final_df = build_query5(spark)

        if mode == "stats":
            excluded_acs = df_acs.filter(
                (col("median_household_income") < 0) | (col("population") <= 0)
            ).count()
            income_250001 = acs_valid.filter(
                col("median_household_income") == 250001
            ).count()
            excluded_businesses = df_bus.join(
                acs_valid.select("zcta"),
                trim(df_bus["postal_code"]) == acs_valid["zcta"],
                how="left_anti",
            ).count()
            print(f"Excluded ZCTAs (ACS special codes / pop <= 0): {excluded_acs}")
            print(f"ZCTAs with income == 250001: {income_250001}")
            print(f"Excluded businesses (unmatched ZIP/ZCTA): {excluded_businesses}")
            return

        print("\n--- EXPLAIN QUERY 5 ---")
        final_df.explain(mode="formatted")

        t0 = time.perf_counter()
        rows = final_df.collect()
        t1 = time.perf_counter()

        print(f"\n[QUERY 5 - {mode.upper()}] Wall-clock time: {t1 - t0:.3f} sec")
        for r in rows:
            print(r)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
