import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, LongType
from pyspark.sql.functions import col, year, to_timestamp, avg

BASE_DIR = "file:///mnt/c/Users/Admin/student"
RAW_REVIEW = f"{BASE_DIR}/datasets/yelp_academic_dataset_review.json"
PARQUET_REVIEW = f"{BASE_DIR}/data/parquet/review"

def main():
    if len(sys.argv) < 2:
        print("Χρήση: spark-submit benchmark_z0.py [infer|explicit|parquet]")
        sys.exit(1)

    mode = sys.argv[1]
    spark = SparkSession.builder \
        .appName(f"Zitoumeno0_Benchmark_{mode}") \
        .getOrCreate()

    start_time = time.perf_counter()

    if mode == "infer":
        df = spark.read.json(RAW_REVIEW)
        res = df.groupBy(year(to_timestamp(col("date"))).alias("year")) \
                .agg(avg("stars").alias("avg_stars"))

    elif mode == "explicit":
        review_schema = StructType([
            StructField("review_id", StringType(), True),
            StructField("user_id", StringType(), True),
            StructField("business_id", StringType(), True),
            StructField("stars", DoubleType(), True),
            StructField("useful", LongType(), True),
            StructField("funny", LongType(), True),
            StructField("cool", LongType(), True),
            StructField("text", StringType(), True),
            StructField("date", StringType(), True)
        ])
        df = spark.read.schema(review_schema).json(RAW_REVIEW)
        res = df.groupBy(year(to_timestamp(col("date"))).alias("year")) \
                .agg(avg("stars").alias("avg_stars"))

    elif mode == "parquet":
        df = spark.read.parquet(PARQUET_REVIEW)
        res = df.groupBy("year") \
                .agg(avg("stars").alias("avg_stars"))

    else:
        raise ValueError("Άγνωστο mode. Επιλογές: infer, explicit, parquet")

    # Εκτύπωση φυσικού πλάνου για ανάλυση (ReadSchema, PushedFilters, PartitionFilters)
    print(f"\n--- EXPLAIN ({mode}) ---")
    res.explain(mode="formatted")

    # Action (collect στο μικρό τελικό αποτέλεσμα)
    rows = res.orderBy("year").collect()
    elapsed = time.perf_counter() - start_time

    print(f"\n[{mode.upper()}] Wall-clock time: {elapsed:.3f} sec")
    for r in rows:
        print(f"Year: {r['year']}, Avg Stars: {r['avg_stars']:.4f}")

    spark.stop()

if __name__ == "__main__":
    main()