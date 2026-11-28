-- 1. Basic whole-dataset aggregation.
SELECT COUNT(*) AS listing_count, AVG(Price) AS mean_price,
       MIN(Price) AS minimum_price, MAX(Price) AS maximum_price
FROM properties;

-- 2. Location counts and average prices.
SELECT Location, COUNT(*) AS listings, AVG(Price) AS mean_price
FROM properties GROUP BY Location ORDER BY listings DESC;

-- 3. Exact median per group using row ranks (works in SQLite).
WITH ranked AS (
  SELECT Location, Price,
         ROW_NUMBER() OVER (PARTITION BY Location ORDER BY Price) AS rn,
         COUNT(*) OVER (PARTITION BY Location) AS n
  FROM properties
)
SELECT Location, COUNT(*) AS listings,
       AVG(CASE WHEN rn IN ((n+1)/2, (n+2)/2) THEN Price END) AS median_price
FROM ranked GROUP BY Location ORDER BY listings DESC;

-- 4. Quartiles (25th, 50th, 75th percentiles) using the nearest-rank method.
WITH ranked AS (
  SELECT Price, ROW_NUMBER() OVER (ORDER BY Price) AS rn,
         COUNT(*) OVER () AS n FROM properties
)
SELECT 'Q1' AS percentile, Price FROM ranked WHERE rn = CASE WHEN 0.25*n = CAST(0.25*n AS INTEGER) THEN CAST(0.25*n AS INTEGER) ELSE CAST(0.25*n AS INTEGER)+1 END
UNION ALL
SELECT 'Median', Price FROM ranked WHERE rn IN (CAST((n+1)/2 AS INTEGER), CAST((n+2)/2 AS INTEGER))
UNION ALL
SELECT 'Q3', Price FROM ranked WHERE rn = CASE WHEN 0.75*n = CAST(0.75*n AS INTEGER) THEN CAST(0.75*n AS INTEGER) ELSE CAST(0.75*n AS INTEGER)+1 END;

-- 5. Price summaries by bedroom count.
SELECT "No. of Bedrooms" AS bedrooms, COUNT(*) AS listings,
       AVG(Price) AS mean_price, MIN(Price) AS minimum_price, MAX(Price) AS maximum_price
FROM properties GROUP BY "No. of Bedrooms" ORDER BY bedrooms;

-- 6. Top locations by median (filter after grouped medians if desired).
WITH ranked AS (
  SELECT Location, Price, ROW_NUMBER() OVER (PARTITION BY Location ORDER BY Price) AS rn,
         COUNT(*) OVER (PARTITION BY Location) AS n FROM properties
), medians AS (
  SELECT Location, AVG(CASE WHEN rn IN ((n+1)/2, (n+2)/2) THEN Price END) AS median_price
  FROM ranked GROUP BY Location
)
SELECT * FROM medians ORDER BY median_price DESC LIMIT 10;
