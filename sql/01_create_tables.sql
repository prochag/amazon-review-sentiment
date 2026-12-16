-- 1. Database
CREATE DATABASE IF NOT EXISTS reviews;

-- 2. Raw TSV table (4 categories in s3://.../final/tsv/)
CREATE EXTERNAL TABLE IF NOT EXISTS reviews.raw_tsv (
  marketplace string,
  customer_id string,
  review_id string,
  product_id string,
  product_parent string,
  product_title string,
  product_category string,
  star_rating int,
  helpful_votes int,
  total_votes int,
  vine string,
  verified_purchase string,
  review_headline string,
  review_body string,
  review_date string
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY '\t'
LINES TERMINATED BY '\n'
LOCATION 's3://sagemaker-us-east-1-139474588633/final/tsv/'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 3. Parquet table, partitioned by product_category (full data)
CREATE TABLE reviews.parquet
WITH (
  format = 'PARQUET',
  external_location = 's3://sagemaker-us-east-1-139474588633/final/parquet/',
  partitioned_by = ARRAY['product_category']
) AS
SELECT
  marketplace, customer_id, review_id, product_id, product_parent, product_title,
  star_rating, helpful_votes, total_votes, vine, verified_purchase,
  review_headline, review_body,
  CAST(YEAR(TRY(DATE(review_date))) AS INTEGER) AS year,
  TRY(DATE(review_date)) AS review_date,
  product_category
FROM reviews.raw_tsv
WHERE star_rating BETWEEN 1 AND 5;

-- 4. Check
SELECT product_category, COUNT(*) AS n
FROM reviews.parquet
GROUP BY product_category
ORDER BY n DESC;
