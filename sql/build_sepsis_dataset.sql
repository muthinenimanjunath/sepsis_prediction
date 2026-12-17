-- =====================================================================
-- SepsiSense: ICU stay-level sepsis dataset from MIMIC-IV (BigQuery)
-- =====================================================================
-- Builds one row per adult ICU stay with demographics, vital signs and
-- lab values aggregated over the stay, plus a Sepsis-3 label.
--
-- Requirements: credentialed PhysioNet access to MIMIC-IV v3.1 on BigQuery.
-- Replace YOUR_PROJECT with your own GCP project before running.
-- Export the final table (Step 5) to data/raw/sepsis_dataset.csv.
-- =====================================================================

-- ======================================================================
-- Step 1 — Adult ICU Cohort
-- ======================================================================
-- Source: icustays, patients, admissions
-- Output: sepsis_project.icu_cohort
CREATE OR REPLACE TABLE
  `YOUR_PROJECT.sepsis_project.icu_cohort` AS
SELECT
  i.subject_id,
  i.hadm_id,
  i.stay_id,
  i.intime,
  i.outtime,
  p.anchor_age      AS age,
  p.gender,
  a.admission_type,
  a.admission_location,
  i.first_careunit  AS icu_type
FROM `physionet-data.mimiciv_3_1_icu.icustays`       i
JOIN `physionet-data.mimiciv_3_1_hosp.patients`      p ON i.subject_id = p.subject_id
JOIN `physionet-data.mimiciv_3_1_hosp.admissions`    a ON i.hadm_id    = a.hadm_id
WHERE p.anchor_age >= 18;

-- ======================================================================
-- Step 2 — Vital Signs Aggregated Over ICU Stay
-- ======================================================================
-- Source: chartevents (joined to icu_cohort by stay_id)
-- Output: sepsis_project.vitals_by_stay
CREATE OR REPLACE TABLE
  `YOUR_PROJECT.sepsis_project.vitals_by_stay` AS
SELECT
  c.stay_id,
  AVG(CASE WHEN ce.itemid = 220045 THEN ce.valuenum END) AS hr_mean,
  MAX(CASE WHEN ce.itemid = 220045 THEN ce.valuenum END) AS hr_max,
  MIN(CASE WHEN ce.itemid = 220045 THEN ce.valuenum END) AS hr_min,
  AVG(CASE WHEN ce.itemid = 220181 THEN ce.valuenum END) AS map_mean,
  MAX(CASE WHEN ce.itemid = 220181 THEN ce.valuenum END) AS map_max,
  MIN(CASE WHEN ce.itemid = 220181 THEN ce.valuenum END) AS map_min,
  AVG(CASE WHEN ce.itemid = 220210 THEN ce.valuenum END) AS rr_mean,
  MAX(CASE WHEN ce.itemid = 220210 THEN ce.valuenum END) AS rr_max,
  MIN(CASE WHEN ce.itemid = 220210 THEN ce.valuenum END) AS rr_min,
  AVG(CASE WHEN ce.itemid = 220277 THEN ce.valuenum END) AS spo2_mean,
  MIN(CASE WHEN ce.itemid = 220277 THEN ce.valuenum END) AS spo2_min
FROM `YOUR_PROJECT.sepsis_project.icu_cohort`   c
LEFT JOIN `physionet-data.mimiciv_3_1_icu.chartevents`        ce
  ON c.stay_id = ce.stay_id
GROUP BY c.stay_id;

-- ======================================================================
-- Step 3 — Laboratory Values Aggregated Over ICU Stay
-- ======================================================================
-- Source: labevents (joined to icu_cohort by hadm_id and filtered to stay window)
-- Output: sepsis_project.labs_by_stay
CREATE OR REPLACE TABLE
  `YOUR_PROJECT.sepsis_project.labs_by_stay` AS
SELECT
  c.stay_id,
  AVG(CASE WHEN le.itemid = 50813 THEN le.valuenum END) AS lactate_mean,
  MAX(CASE WHEN le.itemid = 50813 THEN le.valuenum END) AS lactate_max,
  AVG(CASE WHEN le.itemid = 50912 THEN le.valuenum END) AS creatinine_mean,
  MAX(CASE WHEN le.itemid = 50912 THEN le.valuenum END) AS creatinine_max,
  AVG(CASE WHEN le.itemid = 51301 THEN le.valuenum END) AS wbc_mean,
  MAX(CASE WHEN le.itemid = 51301 THEN le.valuenum END) AS wbc_max,
  MIN(CASE WHEN le.itemid = 51265 THEN le.valuenum END) AS platelets_min,
  MAX(CASE WHEN le.itemid = 50885 THEN le.valuenum END) AS bilirubin_max
FROM `YOUR_PROJECT.sepsis_project.icu_cohort`  c
LEFT JOIN `physionet-data.mimiciv_3_1_hosp.labevents`        le
  ON  c.hadm_id = le.hadm_id
  AND le.charttime BETWEEN c.intime AND c.outtime
GROUP BY c.stay_id;

-- ======================================================================
-- Step 4 — Sepsis Label
-- ======================================================================
-- Source: mimiciv_derived.sepsis3
-- Output: sepsis_project.sepsis_labels
CREATE OR REPLACE TABLE
  `YOUR_PROJECT.sepsis_project.sepsis_labels` AS
SELECT
  c.stay_id,
  CASE WHEN s.stay_id IS NOT NULL THEN 1 ELSE 0 END AS sepsis_label
FROM `YOUR_PROJECT.sepsis_project.icu_cohort`   c
LEFT JOIN `physionet-data.mimiciv_3_1_derived.sepsis3`        s
  ON c.stay_id = s.stay_id;

-- ======================================================================
-- Step 5 — Final Dataset Assembly
-- ======================================================================
-- Output: sepsis_project.sepsis_dataset_by_stay
-- This is the dataset exported as sepsis_dataset.csv
CREATE OR REPLACE TABLE
  `YOUR_PROJECT.sepsis_project.sepsis_dataset_by_stay` AS
SELECT
  c.stay_id,
  c.subject_id,
  c.age,
  c.gender,
  c.admission_type,
  c.admission_location,
  c.icu_type,
  v.hr_mean,     v.hr_max,     v.hr_min,
  v.map_mean,    v.map_max,    v.map_min,
  v.rr_mean,     v.rr_max,     v.rr_min,
  v.spo2_mean,   v.spo2_min,
  l.lactate_mean,     l.lactate_max,
  l.creatinine_mean,  l.creatinine_max,
  l.wbc_mean,         l.wbc_max,
  l.platelets_min,
  l.bilirubin_max,
  lbl.sepsis_label
FROM `YOUR_PROJECT.sepsis_project.icu_cohort`          c
LEFT JOIN `YOUR_PROJECT.sepsis_project.vitals_by_stay` v   ON c.stay_id = v.stay_id
LEFT JOIN `YOUR_PROJECT.sepsis_project.labs_by_stay`   l   ON c.stay_id = l.stay_id
LEFT JOIN `YOUR_PROJECT.sepsis_project.sepsis_labels`  lbl ON c.stay_id = lbl.stay_id;