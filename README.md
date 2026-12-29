# VentureLens: A Machine Learning Approach to Venture Capital Investment Decisions

Which startups should a venture capital (VC) firm look at first, and how much funding should it expect them to raise?
This project answers both questions with machine learning on a Crunchbase-based dataset of **49,438 startups**, and
brings the answers together in an interactive tool called **VentureLens**.

> MSc Applied Statistics and Analytics, DDA 3 course project (Group 6). Mentor: Prof. Nikhil Pawanikar.

**Live links:** [VentureLens tool](https://jazzy-zabaione-e1fd2c.netlify.app/) · [EDA dashboard](https://lambent-dolphin-226fe8.netlify.app/) · [Full project report](https://github.com/chawanaryan19/Venturelens-A-Machine-Learning-approach-for-Venture-Capitals/blob/main/VentureLens_Report.pdf)

---

## What this project does

| | Objective 1: Screening | Objective 2: Sizing |
|---|---|---|
| Question | Will this startup succeed? | How much funding will it raise? |
| Type | Classification | Regression (on log funding) |
| Models | Logistic Regression, SVM (RBF), XGBoost, MLP | XGBoost Regressor, ANN |
| Companies | 18,273 (first funded 2000-2010) | 40,905 (known funding total) |
| Judged by | AUC-ROC, PR-AUC, top-10% lift | RMSLE, R² (log), within 2x/3x, funding-band accuracy |

**Success is defined as:** the startup was *acquired*, **or** it is still *operating* and has raised a *Series B or later* round.
This gives 18.6% successes among companies with a known status (7.7% if only acquisitions were counted).

![Workflow](docs/images/workflow.png)

## Key results (test set)

### Screening

| Model | AUC-ROC | PR-AUC | Top-10% lift | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.651 | 0.491 | 1.626 | 0.413 | 0.825 | 0.550 |
| SVM (RBF) | 0.644 | 0.486 | 1.650 | 0.425 | 0.732 | 0.538 |
| **XGBoost** | **0.669** | **0.511** | **1.665** | 0.429 | 0.810 | **0.561** |
| MLP | 0.654 | 0.498 | 1.626 | 0.401 | 0.852 | 0.545 |
| Random guess | 0.505 | 0.356 | 1.092 | 0.360 | 0.361 | 0.361 |

The best-ranked 10% of startups contains about **1.67 times** as many successes as a random 10%.
A time-aware test (train on startups first funded up to 2007, test on 2008-2010) gives an AUC of 0.61-0.64,
so the signal is real but modest.

![Screening comparison](docs/images/screening_model_comparison.png)

### Sizing

| Model | RMSLE | R² (log) | Within 2x | Within 3x | Band ±1 |
|---|---|---|---|---|---|
| Baseline (median) | 2.338 | -0.004 | 21.8% | 35.4% | 60.5% |
| **XGBoost** | **1.685** | **0.478** | **35.3%** | **51.5%** | **85.0%** |
| ANN | 1.704 | 0.466 | 34.3% | 51.4% | 84.5% |

Funding is shown as one of five bands (below $215K, $215K-$1.0M, $1.0-3.7M, $3.7-13.5M, above $13.5M).
Both models place a startup in the right band or the one next to it about 85% of the time.

![Sizing comparison](docs/images/sizing_model_comparison.png)

## Things we did to keep the results honest

- **Fair cohort.** The data is a snapshot from around 2014, so recent startups have had no time to succeed.
  We only use companies first funded in 2000-2010 (see the chart in [docs/images](docs/images/success_rate_by_first_funding_year.png)).
- **No leakage.** The round A-H columns (which define success) and, for Sizing, all money columns are never used as inputs.
  Year columns are excluded from the main models, because they mostly measure company age.
- **Clean test set.** Imputing and scaling sit inside the pipelines. The decision cut-off for each model is chosen on
  out-of-fold *training* scores, never on the test set.
- **Baselines.** Every model must beat simple rules that learn nothing.

## VentureLens

VentureLens lets an investor set a budget and rules, see what four models think of each startup, tick the companies
they like, and split the money between them. The investor always has the last say. Details and screenshots are in
[docs/venturelens.md](docs/venturelens.md).

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                       # how to get investments_VC.csv (the file itself is not uploaded)
├── src/
│   └── vc_screening_and_sizing.py      # full pipeline: Screening + Sizing + charts + saving models
├── reports/
│   └── Project_Report.docx             # full written report
├── docs/
│   ├── venturelens.md                  # how the tool works, with screenshots
│   └── images/                         # charts and screenshots used in this repo
└── outputs/                            # created when you run the code (ignored by git)
```

## How to run

```bash
# 1. Get the code
git clone https://github.com/<your-username>/venturelens-vc-ml.git
cd venturelens-vc-ml

# 2. Create an environment and install the libraries
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Add the dataset (see data/README.md)
#    -> data/investments_VC.csv

# 4. Run the full pipeline
python src/vc_screening_and_sizing.py
```

The script runs Screening first, then Sizing, and saves everything to `outputs/`:
processed data and the train/test company ids (`outputs/processed_data/`), the trained models, result tables and charts
(`outputs/models/`). A full run takes a while because of the hyperparameter searches (set `FAST_DEBUG = True`
in the Sizing settings to only check that the code runs).

Python 3.10 or newer is recommended. Because neural networks and random searches have a random part, a re-run can differ
from the tables above in the third decimal place.

## Limitations

- The data is a snapshot from around 2014, and it has no founder, product or revenue information.
- The Screening signal is modest (AUC about 0.67). It is a tool to sort a list, not to decide.
- The funding estimate is within a factor of 2 for about one startup in three. Use the band, not the exact number.
- Success is a defined proxy, and the data has no investment returns, so no profit is claimed.

## Future work

Risk-based decisions, sentiment analysis of founder and news text, reinforcement learning for multi-round allocation,
large language models to read pitch decks, calibrated probabilities, funding ranges (quantile regression), and testing on
return data. See Chapter 14 of the report.

## Team

Group 6, DDA 3: Kimaya Prabhudesai, Divya Padhi, Anupama Gonga, Aaboli Chavan, Aryan Chawan.

## Acknowledgements and references

Built on a Crunchbase-based startup dataset. Main references: Arroyo et al. (2019), *IEEE Access*; Bai and Zhao (2021),
*Systems*; Chen and Guestrin (2016), XGBoost; Pedregosa et al. (2011), scikit-learn. The full list is in the report.

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The dataset is not included and keeps the licence of its source.
