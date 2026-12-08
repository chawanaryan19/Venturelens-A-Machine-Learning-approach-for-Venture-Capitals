# Data

The dataset is **not stored in this repository**. It is a Crunchbase-based startup
investments file (`investments_VC.csv`) with 49,438 rows and 39 columns, collected
up to about 2014.

## How to get it
1. Download `investments_VC.csv` from the source you used for the course project
   (for example, the public "Startup Investments (Crunchbase)" dataset on Kaggle).
2. Check the licence / terms of the source before sharing the file.
3. Place the file here, with exactly this name:

```
data/investments_VC.csv
```

The file is listed in `.gitignore`, so it will not be uploaded by accident.

## Main columns used
| Group | Columns |
|---|---|
| Outcome | `status` (operating / acquired / closed) |
| Funding | `funding_total_usd`, `funding_rounds`, `seed`, `angel`, `round_A` ... `round_H` |
| Location | `country_code`, `state_code`, `region`, `city` |
| Industry | `category_list`, `market` |
| Dates | `founded_at`, `first_funding_at`, `last_funding_at` |
