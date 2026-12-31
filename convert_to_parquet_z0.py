from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, 
    LongType, IntegerType, FloatType, ArrayType
)
from pyspark.sql.functions import (
    col, parse_json, year, to_timestamp, split, slice, transform
)

BASE_DIR = "file:///mnt/c/Users/Admin/student"
DATASETS_DIR = f"{BASE_DIR}/datasets"
PARQUET_DIR = f"{BASE_DIR}/data/parquet"

def main():
    spark = SparkSession.builder \
        .appName("Zitoumeno0_ConvertToParquet") \
        .getOrCreate()

    # 1. Yelp Business (attributes & hours ως αντικείμενα μέσω parse_json)
    business_schema = StructType([
        StructField("business_id", StringType(), True),
        StructField("name", StringType(), True),
        StructField("city", StringType(), True),
        StructField("state", StringType(), True),
        StructField("postal_code", StringType(), True),
        StructField("latitude", DoubleType(), True),
        StructField("longitude", DoubleType(), True),
        StructField("stars", DoubleType(), True),
        StructField("review_count", LongType(), True),
        StructField("is_open", IntegerType(), True),
        StructField("attributes", StringType(), True),
        StructField("categories", StringType(), True),
        StructField("hours", StringType(), True)
    ])

    df_business = spark.read.schema(business_schema) \
        .json(f"{DATASETS_DIR}/yelp_academic_dataset_business.json") \
        .withColumn("attributes", parse_json(col("attributes"))) \
        .withColumn("hours", parse_json(col("hours")))

    df_business.write.mode("overwrite").parquet(f"{PARQUET_DIR}/business")

    # 2. Yelp Review (με εξαγωγή έτους και partitionBy("year"))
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

    df_review = spark.read.schema(review_schema) \
        .json(f"{DATASETS_DIR}/yelp_academic_dataset_review.json") \
        .withColumn("year", year(to_timestamp(col("date"))))

    df_review.write.mode("overwrite") \
        .partitionBy("year") \
        .parquet(f"{PARQUET_DIR}/review")

    # 3. Yelp User
    user_schema = StructType([
        StructField("user_id", StringType(), True),
        StructField("name", StringType(), True),
        StructField("review_count", LongType(), True),
        StructField("yelping_since", StringType(), True),
        StructField("useful", LongType(), True),
        StructField("funny", LongType(), True),
        StructField("cool", LongType(), True),
        StructField("elite", StringType(), True),
        StructField("friends", StringType(), True),
        StructField("fans", LongType(), True),
        StructField("average_stars", DoubleType(), True),
        StructField("compliment_hot", LongType(), True),
        StructField("compliment_more", LongType(), True),
        StructField("compliment_profile", LongType(), True),
        StructField("compliment_cute", LongType(), True),
        StructField("compliment_list", LongType(), True),
        StructField("compliment_note", LongType(), True),
        StructField("compliment_plain", LongType(), True),
        StructField("compliment_cool", LongType(), True),
        StructField("compliment_funny", LongType(), True),
        StructField("compliment_writer", LongType(), True),
        StructField("compliment_photos", LongType(), True)
    ])

    df_user = spark.read.schema(user_schema) \
        .json(f"{DATASETS_DIR}/yelp_academic_dataset_user.json")

    df_user.write.mode("overwrite").parquet(f"{PARQUET_DIR}/user")

    # 4. GloVe (πίνακας με 101 θέσεις, θέση 0 μετατροπή της λέξης σε STRING με όνομα word, θέσεις 1-101 ARRAY<FLOAT> με όνομα vec)
    df_glove_raw = spark.read.text(f"{DATASETS_DIR}/glove.6B.100d.txt")
    df_glove = df_glove_raw.select(
        split(col("value"), " ").alias("tokens")
    ).select(
        col("tokens")[0].cast(StringType()).alias("word"),
        transform(
            slice(col("tokens"), 2, 100),
            lambda x: x.cast(FloatType())
        ).alias("vec")
    )

    df_glove.write.mode("overwrite").parquet(f"{PARQUET_DIR}/glove")

    # 5. ACS ZCTA (delimiter ";", zcta ως STRING)
    acs_schema = StructType([
        StructField("zcta", StringType(), True),
        StructField("median_household_income", LongType(), True),
        StructField("population", LongType(), True)
    ])

    df_acs = spark.read \
        .option("header", "true") \
        .option("delimiter", ";") \
        .schema(acs_schema) \
        .csv(f"{DATASETS_DIR}/acs_zcta.csv")

    df_acs.write.mode("overwrite").parquet(f"{PARQUET_DIR}/acs_zcta")

    spark.stop()

if __name__ == "__main__":
    main()