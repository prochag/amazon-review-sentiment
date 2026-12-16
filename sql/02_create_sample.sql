-- 3% hash sample, 3-class label, customer-based 80/10/10 split
CREATE TABLE reviews.sample
WITH (format = 'PARQUET',
      external_location = 's3://sagemaker-us-east-1-139474588633/final/sample/') AS
SELECT review_id, customer_id, product_category, star_rating, verified_purchase, year,
       review_headline, review_body,
       CASE WHEN star_rating <= 2 THEN 0 WHEN star_rating = 3 THEN 1 ELSE 2 END AS label,
       CASE WHEN ABS(from_big_endian_64(xxhash64(to_utf8(customer_id)))) % 100 < 80 THEN 'train'
            WHEN ABS(from_big_endian_64(xxhash64(to_utf8(customer_id)))) % 100 < 90 THEN 'validation'
            ELSE 'test' END AS split
FROM reviews.parquet
WHERE ABS(from_big_endian_64(xxhash64(to_utf8(review_id)))) % 10000 < 300
  AND review_body IS NOT NULL AND length(review_body) > 0;
