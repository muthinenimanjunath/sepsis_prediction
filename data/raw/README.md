# Data (not included)

The modelling dataset is derived from **MIMIC-IV v3.1**, which is distributed by PhysioNet under a
credentialed-access data use agreement. Under that agreement the data (including derived extracts)
can't be redistributed, so it isn't stored in this repository.

To reproduce it:

1. Complete PhysioNet credentialing and get access to MIMIC-IV on Google BigQuery.
2. Run [`sql/build_sepsis_dataset.sql`](../../sql/build_sepsis_dataset.sql) in your own GCP project
   (replace `YOUR_PROJECT`).
3. Export the final table to `data/raw/sepsis_dataset.csv` (about 94,444 rows, 27 columns).

The column definitions are in [`data/schema/sepsis_schema.csv`](../schema/sepsis_schema.csv).
