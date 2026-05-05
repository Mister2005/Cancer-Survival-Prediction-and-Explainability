-- ============================================================
-- Cancer Survival Prediction - SQL Analytics Layer (Phase 8)
-- Engine: DuckDB (runs directly on CSV/Parquet files)
-- Usage: duckdb < sql/analytics.sql
--   or:  python sql/analytics.py
-- ============================================================

-- Load combined dataset into a virtual table
CREATE TABLE tcga_data AS
SELECT * FROM read_csv_auto('data/processed/combined_dataset.csv');

-- ============================================================
-- Q1: Patient Cohort Summary (Standard "Table 1")
-- Generates a cohort summary report grouped by cancer type
-- ============================================================
SELECT
    cancer_type,
    COUNT(*) AS n_total,
    SUM(CAST(E AS INTEGER)) AS n_events,
    ROUND(
        100.0 * SUM(CAST(E AS INTEGER)) / COUNT(*), 2
    ) AS event_rate_pct,
    ROUND(
        AVG(CAST(
            "clinical_age_at_diagnosis.diagnoses"
            AS DOUBLE
        )), 1
    ) AS median_age,
    ROUND(AVG(CAST(T AS DOUBLE)), 0) AS avg_followup_days,
    MIN(CAST(T AS DOUBLE)) AS min_followup_days,
    MAX(CAST(T AS DOUBLE)) AS max_followup_days
FROM tcga_data
GROUP BY cancer_type
ORDER BY cancer_type;


-- ============================================================
-- Q2: Survival Rate by Pathologic Stage and Cancer Type
-- Key insight: does Stage IV always predict worst outcome?
-- ============================================================
SELECT
    cancer_type,
    COALESCE(
        "clinical_ajcc_pathologic_stage.diagnoses",
        'Unknown'
    ) AS pathologic_stage,
    COUNT(*) AS n_patients,
    SUM(CAST(E AS INTEGER)) AS n_events,
    ROUND(
        100.0 * SUM(CAST(E AS INTEGER)) / COUNT(*), 2
    ) AS event_rate_pct,
    ROUND(
        100.0 * SUM(CAST(survival_5yr_label AS INTEGER))
        / COUNT(*), 2
    ) AS five_yr_survival_pct
FROM tcga_data
WHERE "clinical_ajcc_pathologic_stage.diagnoses"
    IS NOT NULL
GROUP BY
    cancer_type,
    "clinical_ajcc_pathologic_stage.diagnoses"
ORDER BY cancer_type, pathologic_stage;


-- ============================================================
-- Q3: Top Mutated Genes per Cancer Type
-- Counts mutation frequency per gene per cancer
-- ============================================================
SELECT
    cancer_type,
    gene_name,
    SUM(mutation_count) AS total_mutations,
    COUNT(*) AS patients_with_mutation
FROM (
    SELECT
        cancer_type,
        UNNEST(
            regexp_split_to_array(
                COLUMNS('^mut_'),
                ','
            )
        ) AS gene_name,
        1 AS mutation_count
    FROM tcga_data
) mutations
GROUP BY cancer_type, gene_name
ORDER BY cancer_type, total_mutations DESC
LIMIT 30;


-- ============================================================
-- Q4: 5-Year Survival Distribution by Cancer Type
-- ============================================================
SELECT
    cancer_type,
    survival_5yr_label,
    COUNT(*) AS count,
    ROUND(
        100.0 * COUNT(*)
        / SUM(COUNT(*)) OVER (PARTITION BY cancer_type),
        2
    ) AS pct
FROM tcga_data
GROUP BY cancer_type, survival_5yr_label
ORDER BY cancer_type, survival_5yr_label;


-- ============================================================
-- Q5: Prediction Accuracy by Subgroup
-- Joins model predictions with actual outcomes
-- Computes accuracy broken down by age group and cancer type
-- NOTE: Requires predictions CSV from Phase 5 output
-- ============================================================
-- This query assumes a predictions table has been loaded:
-- CREATE TABLE predictions AS
-- SELECT * FROM read_csv_auto('outputs/predictions.csv');

-- SELECT
--     p.cancer_type,
--     CASE
--         WHEN p.age < 50 THEN '<50'
--         WHEN p.age BETWEEN 50 AND 65 THEN '50-65'
--         ELSE '>65'
--     END AS age_group,
--     COUNT(*) AS n_patients,
--     SUM(CASE
--         WHEN p.predicted = p.actual THEN 1
--         ELSE 0
--     END) AS correct,
--     ROUND(
--         100.0 * SUM(CASE
--             WHEN p.predicted = p.actual THEN 1
--             ELSE 0
--         END) / COUNT(*), 2
--     ) AS accuracy_pct
-- FROM predictions p
-- GROUP BY p.cancer_type, age_group
-- ORDER BY p.cancer_type, age_group;


-- ============================================================
-- Q6: Demographic Distribution
-- ============================================================
SELECT
    cancer_type,
    COUNT(*) AS total,
    ROUND(
        AVG(CAST(
            "clinical_age_at_diagnosis.diagnoses"
            AS DOUBLE
        )), 1
    ) AS mean_age,
    ROUND(
        STDDEV(CAST(
            "clinical_age_at_diagnosis.diagnoses"
            AS DOUBLE
        )), 1
    ) AS std_age
FROM tcga_data
WHERE "clinical_age_at_diagnosis.diagnoses" IS NOT NULL
GROUP BY cancer_type
ORDER BY cancer_type;
