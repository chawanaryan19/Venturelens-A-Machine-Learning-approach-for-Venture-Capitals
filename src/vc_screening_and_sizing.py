# -*- coding: utf-8 -*-
"""
OBJECTIVE 1 - SCREENING: which startups are likely to succeed?

Final script (ported from New.py). What changed compared with the old version, and why:

 1. TARGET      success = acquired OR (operating AND reached Series B or later), 0 otherwise.
                (old script used "acquired only" and only looked at round_B)
 2. COHORT      only companies FIRST FUNDED in 2000-2010 are modelled, so every company had time to
                reach Series B before the ~2014 snapshot. Companies with no founded_year are kept.
 3. YEARS       every model is judged WITHOUT year/era columns (honest). A second run WITH them shows
                how much of the score is just company age.
 4. FEATURES    early-funding signals added: seed, angel, age at first funding (Screening only!
                never use these in the Sizing model, they are parts of the funding total).
 5. THRESHOLD   one rule for all models: the cut-off is chosen on TRAINING out-of-fold scores,
                never on the test set. Models are compared on threshold-free metrics
                (AUC, PR-AUC, top-10% lift). F1 is shown, but it is not the main yardstick.
 6. BASELINES   the "Academic Target" lines are replaced by baselines that learn nothing.
 7. CHECKS      time-aware test (train first-funded <= 2007, test 2008-2010) and CV stability on AUC.
 8. IDS         train/test company ids are saved, so Sizing can reuse the SAME split.
"""

# Libraries

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, StratifiedShuffleSplit,
    GridSearchCV, RandomizedSearchCV, cross_val_predict, cross_val_score
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_curve,
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, accuracy_score
)
import xgboost as xgb

warnings.filterwarnings('ignore')


###############################################################################
# PROJECT SETTINGS  (change things here, nowhere else)
###############################################################################

# Paths are relative to the repository root, so the script runs on any computer.
#   data/investments_VC.csv   <- put the dataset here (see data/README.md)
#   outputs/                  <- everything the script saves goes here
try:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:                      # e.g. running inside a notebook
    BASE_DIR = os.getcwd()
DATA_FILE = os.path.join(BASE_DIR, "data", "investments_VC.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "outputs", "processed_data")
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
FIG_DIR = os.path.join(MODELS_DIR, "figures")
for folder in (PROCESSED_DIR, MODELS_DIR, FIG_DIR):
    os.makedirs(folder, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20                       # 80% train / 20% test
COHORT_START, COHORT_END = 2000, 2010  # first-funding years kept (the "fair cohort")
TIME_SPLIT_LAST_TRAIN_YEAR = 2007      # time-aware check: train <= 2007, test 2008-2010
TOP_N_CATEGORIES = 15                  # industry dummies
USE_EARLY_FUNDING_FEATURES = True      # seed / angel / age at first funding (Screening only)
CV_FOLDS = 3                           # folds used while tuning (raise to 5 if you have time)
N_ITER_XGB = 30                        # random-search tries for XGBoost
N_ITER_MLP = 15                        # random-search tries for the MLP

LATER_ROUNDS = ['round_B', 'round_C', 'round_D', 'round_E', 'round_F', 'round_G', 'round_H']


###############################################################################
# LOAD DATA AND BUILD THE PROJECT SUCCESS DEFINITION
###############################################################################

df = pd.read_csv(DATA_FILE, encoding='latin1')
df.columns = df.columns.str.strip()      # some column names have stray spaces (' market ', ...)

# success = acquired OR (operating AND reached Series B or later); rows with no status stay NaN
status_lc = df['status'].str.lower()
reached_B_plus = df[LATER_ROUNDS].fillna(0).sum(axis=1) > 0     # B, C, D ... H (not only round_B)
df['success'] = np.where(
    df['status'].isna(), np.nan,
    ((status_lc == 'acquired') | ((status_lc == 'operating') & reached_B_plus)).astype(float)
)


###############################################################################
# EXPLORATORY DATA ANALYSIS
###############################################################################


print(f"Dataset Shape: {df.shape}")
# Dataset Shape: (49438, 39)
print(f"Columns {df.columns.tolist()}")
print(df.head())


# Data types, memory usage, amount of non-null values per column
print(df.info())

# Ignoring warnings
warnings.filterwarnings('ignore')

# Plotting style
plt.style.use('default')
sns.set_palette("husl")


###############    1. Data Quality Assessment     ###################
# Looked at all the data features, missing values, duplicates, etc.

# Early Data Quality Assessment 
print("Early Data Quality Assessment")
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({
    'Column': missing_data.index,
    'Missing_Count': missing_data.values,
    'Missing_Percentage': missing_percent.values
}).sort_values('Missing_Percentage', ascending=False)

print("\nTop 10 Columns with Most Missing Values:")
print(missing_df.head(10))

# Visualize missing data pattern
plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
missing_df.head(15).plot(x='Column', y='Missing_Percentage', kind='bar')
plt.title('Missing Data by Column')
plt.xticks(rotation=45)
plt.ylabel('Missing Percentage')

# Checking for duplicate companies
duplicates = df.duplicated(subset=['name']).sum()
print(f"Duplicate company names: {duplicates}")

# Data type issues
print(f"Data Types Summary:")
print(df.dtypes.value_counts())



# Duplicate Company Investigation

# Some duplicate example
duplicate_names = df[df.duplicated(subset=['name'], keep=False)]['name'].value_counts().head(10)
print("Most frequent duplicate company names:")
print(duplicate_names)

# Checking if duplicates have different data respectively
sample_duplicate = duplicate_names.index[0]   # Change 0 to 1 will see the further changes
duplicate_rows = df[df['name'] == sample_duplicate]
print(f"\nExample: All rows for '{sample_duplicate}':")
print(duplicate_rows[['name', 'status', 'founded_year', 'funding_total_usd', 'country_code']].head())



###############    2. Target Variable Analysis (Status)     ###################
# Status counts and the project success definition (Acquired OR Operating + Series B or later)

print("Target Variable Analysis")

# Cleaning and analyzing status column

df_clean_status = df.dropna(subset=['status'])
status_counts = df_clean_status['status'].value_counts()
print(f"\nCompany Status Distribution:")
print(status_counts)
print(f"\nStatus Percentages:")
print((status_counts / status_counts.sum() * 100).round(2))

# Visualizing status distribution

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
status_counts.plot(kind='bar', color='skyblue')
plt.title('Company Status Distribution')
plt.xticks(rotation=45)

plt.subplot(1, 3, 2)
status_counts.plot(kind='pie', autopct='%1.1f%%')
plt.title('Status Distribution (Pie Chart)')

# Project "Success" definition (built at the top of the script)
plt.subplot(1, 3, 3)

project_success = int(df_clean_status['success'].sum())
project_not_success = len(df_clean_status) - project_success

success_comparison = pd.Series({
    'Success': project_success,
    'Not Success': project_not_success
})
success_comparison.plot(kind='bar', color=['green', 'red'])
plt.title('Project Success Definition\n(Acquired OR Operating + Series B or later)')
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()
# Success (1) = acquired OR (operating AND reached Series B or later). Everything else = 0.

###############    3. Funding Deep Dive     ###################
# Looking into the funds section where rounds, type of funding, total funding acc to types, 
# Funding plot is only done in this 
print("Funding Analysis")

# Clean funding_total_usd column (commas, converting to numeric)

def clean_funding(funding_str):
    if pd.isna(funding_str) or funding_str in ['', ' ', '-']:
        return np.nan
    try:
        # Remove commas and convert to float
        cleaned = str(funding_str).replace(',', '').replace(' ', '')
        return float(cleaned)
    except:
        return np.nan
    
df['funding_clean'] = df['funding_total_usd'].apply(clean_funding)

# Funding statistics

funding_stats = df['funding_clean'].describe()
print("Funding Statistics (USD):")
print(funding_stats)

# Funding by status

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
df.boxplot(column='funding_clean', by='status', ax=plt.gca())
plt.yscale('log')
plt.title('Funding by Status (Log Scale)')
plt.suptitle('')

# Funding rounds analysis

plt.subplot(2, 3, 2)
funding_rounds_cols = ['round_A', 'round_B', 'round_C', 'round_D', 'round_E', 'round_F', 'round_G', 'round_H']
round_counts = df[funding_rounds_cols].sum().sort_values(ascending=False)
round_counts.plot(kind='bar', color='lightcoral')
plt.title('Companies Reaching Each Funding Round')
plt.xticks(rotation=45)

# Funding types analysis

plt.subplot(2, 3, 3)
funding_types = ['seed', 'angel', 'venture', 'private_equity']
type_counts = df[funding_types].sum().sort_values(ascending=False)
type_counts.plot(kind='bar', color='lightblue')
plt.title('Funding Types Distribution')
plt.xticks(rotation=45)

# Successful companies funding analysis

plt.subplot(2, 3, 4)
acquired_companies = df[df['status'].str.lower() == 'acquired']
if len(acquired_companies) > 0:
    acquired_companies['funding_clean'].hist(bins=30, alpha=0.7, label='Acquired', color='black')
operating_companies = df[df['status'].str.lower() == 'operating']
if len(operating_companies) > 0:
    operating_companies['funding_clean'].hist(bins=30, alpha=0.7, label='Operating', color='blue')
plt.xlabel('Total Funding (USD)')
plt.ylabel('Number of Companies')
plt.title('Funding Distribution by Status')
plt.legend()
plt.yscale('log')

# Round progression analysis
plt.subplot(2, 3, 5)
def get_max_round_reached(row):
   if row.any():
       return row.astype(bool)[::-1].idxmax()
   else:
       return 'No Funding'

df['max_round_reached'] = df[funding_rounds_cols].apply(get_max_round_reached, axis=1)

round_progression = df['max_round_reached'].value_counts()
round_progression.plot(kind='bar', color='orange')
plt.title('Maximum Round Reached')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


###############    4. Geographic Intelligence     ###################
# It plots graphs of countries where most startup are there
#  Success rate by country (project success definition)
# Region and City wise Startup count 

print("Geographic Analysis")

# Country analysis (top 15)
country_counts = df['country_code'].value_counts().head(15)
print("Top 15 Countries by Number of Startups:")
print(country_counts)

plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
country_counts.plot(kind='bar', color='steelblue')
plt.title('Top 15 Countries by Startup Count')
plt.xticks(rotation=45)

# Success rate by country (top 10)
plt.subplot(2, 2, 2)
top_countries = country_counts.head(10).index
country_success = []
for country in top_countries:
    country_data = df[df['country_code'] == country]
    success_rate = country_data['success'].mean() * 100     # NaN status rows are ignored
    country_success.append(0 if pd.isna(success_rate) else success_rate)

plt.bar(top_countries, country_success, color='darkgreen')
plt.title('Success Rate by Country (Top 10 Countries)')
plt.ylabel('Success Rate (%)')
plt.xticks(rotation=45)

#Region analysis (top 10)
plt.subplot(2, 2, 3)
region_counts = df['region'].value_counts().head(10)
region_counts.plot(kind='bar', color='purple')
plt.title('Top 10 Regions by Startup Count')
plt.xticks(rotation=45)

# City analysis (top 10)
plt.subplot(2, 2, 4)
city_counts = df['city'].value_counts().head(10)
city_counts.plot(kind='bar', color='darkorange')
plt.title('Top 10 Cities by Startup Count')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


###############    5. Industry Analysis     ###################
# Categorize the data into different industries and give count os number of companies for each category
print("Industry Analysis")

# Cleans and analyszes categories
def extract_categories(category_string):
    if pd.isna(category_string):
        return []
    # Remove pipes and split
    categories = category_string.replace('|', ' ').split()
    result = []
    for cat in categories:
        stripped_cat = cat.strip()
        if stripped_cat:
            result.append(stripped_cat)
    return result

# Gets all categories
all_categories = []
for cat_list in df['category_list'].dropna():
    all_categories.extend(extract_categories(cat_list))

category_counts = pd.Series(all_categories).value_counts().head(20)
print("Top 20 Industry Categories:")
print(category_counts)

plt.figure(figsize=(15, 8))

plt.subplot(2, 1, 1)
category_counts.plot(kind='bar', color='teal')
plt.title('Top 20 Industry Categories')
plt.xticks(rotation=45)

# Market Analysis

plt.subplot(2, 1, 2)
market_counts = df['market'].value_counts().head(15)
market_counts.plot(kind='bar', color='maroon')
plt.title('Top 15 Markets')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


###############    6. Temporal Analysis     ###################
# The systematic study and examination of time-stamped data which tells us about the startup
# when it was founded according to the year., also the 3 eras were considered
# For 1st funding also it was used

print("Temporal Analysis")

# Founded Year Analysis
founded_year_counts = df['founded_year'].value_counts().sort_index()
print(f"Founded Year Range: {df['founded_year'].min()} to {df['founded_year'].max()}")
print(f"Most active founding years:")
print(founded_year_counts.tail(20))

plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
founded_year_counts.plot(kind='line', marker='o', color='navy')
plt.title('Startups Founded by Year')
plt.xlabel('Year')
plt.ylabel('Number of Startups Founded')
plt.xticks(ticks=range(1900, 2021, 10), rotation=45)

# Success Rate by Founding Era
plt.subplot(2, 2, 2)
eras = {
    'Dot-com Era (1995-2000)': (1995, 2000),
    'Post-crash (2001-2008)': (2001, 2008),
    'Recovery (2009-2015)': (2009, 2015)
}

era_success_rates = []
era_names = []
for era_name, (start_year, end_year) in eras.items():
   era_data = df[(df['founded_year'] >= start_year) & (df['founded_year'] <= end_year)]
   success_rate = era_data['success'].mean() * 100          # NaN status rows are ignored
   era_success_rates.append(0 if pd.isna(success_rate) else success_rate)
   era_names.append(era_name)

plt.bar(era_names, era_success_rates, color='darkred')
plt.title('Success Rate by Founded Era')
plt.ylabel('Success Rate (%)')
plt.xticks(rotation=45)

# Funding Timeline Analysis

plt.subplot(2, 2, 3)
# Convert funding dates to datetime for analysis
df['first_funding_year'] = pd.to_datetime(df['first_funding_at'], errors='coerce').dt.year
funding_by_year = df['first_funding_year'].value_counts().sort_index()
funding_by_year.plot(kind='line', marker='s', color='darkgreen')
plt.title('First Funding Events by Year')
plt.xlabel('Year')
plt.ylabel('Number of First Funding Events')

plt.subplot(2, 2, 4)
# Time between founding and first funding
df['founded_at_clean'] = pd.to_datetime(df['founded_at'], errors='coerce')
df['first_funding_clean'] = pd.to_datetime(df['first_funding_at'], errors='coerce')
df['time_to_funding'] = (df['first_funding_clean'] - df['founded_at_clean']).dt.days / 365.25

time_to_funding = df['time_to_funding'].dropna()
time_to_funding[time_to_funding >= 0].hist(bins=30, color='gold', alpha=0.7)
plt.title('Time from Founding to First Funding (Years)')
plt.xlabel('Years')
plt.ylabel('Number of Companies')

plt.tight_layout()
plt.show()


###############    7. Correlation Analysis     ###################
# Use to draw corrleation between variables
print("Correlation Analysis")

# Select numeric columns for correlation
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# Remove columns with too many zeros or missing values
numeric_cols = [col for col in numeric_cols if df[col].nunique() > 1]

correlation_matrix = df[numeric_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0, 
            square=True, linewidths=0.5)
plt.title('Correlation Matrix of Numeric Features')
plt.tight_layout()
plt.show()



###############    8. Success Prediciton Insights     ###################
# Values for aquired and Operating varible prediction
print("Success Prediction Insights")

# Compare acquired vs operating companies
acquired_df = df[df['status'].str.lower() == 'acquired'].copy()
operating_df = df[df['status'].str.lower() == 'operating'].copy()

print(f"Acquired companies: {len(acquired_df)}")
print(f"Operating companies: {len(operating_df)}")

if len(acquired_df) > 0 and len(operating_df) > 0:
    print("\nKey Differences (Acquired vs Operating):")
    
    # Funding comparison
    acq_avg_funding = acquired_df['funding_clean'].mean()
    op_avg_funding = operating_df['funding_clean'].mean()
    print(f"Average funding - Acquired: ${acq_avg_funding:,.0f}, Operating: ${op_avg_funding:,.0f}")
    
    # Round comparison
    acq_rounds = acquired_df['funding_rounds'].mean()
    op_rounds = operating_df['funding_rounds'].mean()
    print(f"Average funding rounds - Acquired: {acq_rounds:.1f}, Operating: {op_rounds:.1f}")
    
    # Geographic distribution
    print(f"\nTop countries for acquired companies:")
    print(acquired_df['country_code'].value_counts().head(20))



###############################################################################
# DATA PREPROCESSING AND FEATURE ENGINEERING
###############################################################################

###############    1. Data audit and cleaning     ###################
# Remove blank rows and repeated company ids (same permalink = same company).
# NOTE: companies that only share a NAME are different companies, so names are not used for this.

print("\nDATA AUDIT")
rows_before = len(df)
df = df[df['permalink'].notna()].drop_duplicates(subset='permalink', keep='first').copy()
print(f"Rows: {rows_before:,} -> {len(df):,} after removing blank / repeated company ids")
print(f"Missing status:        {int(df['status'].isna().sum()):,}")
print(f"Missing founded_year:  {int(df['founded_year'].isna().sum()):,} "
      f"({df['founded_year'].isna().mean()*100:.1f}%)  <- the old 1995-2015 filter silently dropped all of these")
print(f"Missing first funding: {int(df['first_funding_at'].isna().sum()):,}")


###############    2. Dates     ###################
# Impossible dates become "missing" instead of confusing the model.

df['first_funding_year'] = pd.to_datetime(df['first_funding_at'], errors='coerce').dt.year
df.loc[df['first_funding_year'] < 1990, 'first_funding_year'] = np.nan

df['founded_year_clean'] = df['founded_year'].where(df['founded_year'] >= 1900)

# How old the company was when it got its first funding (an AGE, not a calendar year)
df['age_at_first_funding'] = df['first_funding_year'] - df['founded_year_clean']
df.loc[df['age_at_first_funding'] < 0, 'age_at_first_funding'] = np.nan


###############    3. Target variable and fair cohort     ###################
print("\nTARGET VARIABLE")

df_clean = df[df['status'].notna()].copy()
df_clean['target'] = df_clean['success'].astype(int)
df_clean['in_fair_cohort'] = df_clean['first_funding_year'].between(COHORT_START, COHORT_END)

strict_rate = (df_clean['status'].str.lower() == 'acquired').mean() * 100
print(f"Old target (acquired only):                         {strict_rate:.1f}% positive  "
      f"({(1 - strict_rate/100) / (strict_rate/100):.1f} : 1)")
print(f"Project target (acquired OR operating + B or later): {df_clean['target'].mean()*100:.1f}% positive  "
      f"({(1 - df_clean['target'].mean()) / df_clean['target'].mean():.1f} : 1)   <- used from now on")

# Why a fair cohort? Young companies have not had time to reach Series B yet.
print("\nSuccess rate by FIRST-FUNDING year (it falls because recent companies had less time, not because they are worse):")
by_year = df_clean.groupby('first_funding_year')['target'].agg(['count', 'mean'])
print((by_year.loc[1998:2014].assign(success_pct=lambda t: (t['mean'] * 100).round(1))[['count', 'success_pct']]).T.to_string())

print(f"\nFair cohort (first funded {COHORT_START}-{COHORT_END}): {int(df_clean['in_fair_cohort'].sum()):,} companies, "
      f"success rate {df_clean.loc[df_clean['in_fair_cohort'], 'target'].mean()*100:.1f}%")


###############    4. Feature engineering (only information known EARLY in a company's life)     ###################
model_df = df_clean[df_clean['in_fair_cohort']].copy()

# ---- 4a. Geography: how many startups share the region / city (company counts only, no outcomes) ----
def create_density_tiers(counts_series, n_tiers=5):
    """Ranks regions (or cities) by company count and cuts them into 5 equal groups: 1 = small, 5 = big."""
    tiers = pd.qcut(counts_series.rank(method='first'), q=n_tiers, labels=range(1, n_tiers + 1), duplicates='drop')
    return tiers.astype(float)

region_tier_map = create_density_tiers(df['region'].value_counts())
city_tier_map = create_density_tiers(df['city'].value_counts())
model_df['region_startup_density'] = model_df['region'].map(region_tier_map)
model_df['city_startup_density'] = model_df['city'].map(city_tier_map)

# Missing region / city -> the most common tier (same idea as before, written so it works in every pandas version)
model_df['region_startup_density'] = model_df['region_startup_density'].fillna(model_df['region_startup_density'].mode()[0])
model_df['city_startup_density'] = model_df['city_startup_density'].fillna(model_df['city_startup_density'].mode()[0])

model_df['is_usa'] = (model_df['country_code'] == 'USA').astype(int)

# ---- 4b. Industry: top categories as 0/1 columns ----
def clean_and_extract_categories(category_string):
    """Splits 'Software|Mobile' into ['software', 'mobile'] and removes junk tokens."""
    if pd.isna(category_string):
        return []
    parts = category_string.replace('|', ' ').split()
    return [p.strip().lower() for p in parts if p.strip() and p not in ['and', '&']]

categories_clean = model_df['category_list'].apply(clean_and_extract_categories)
category_counts = pd.Series([c for lst in categories_clean for c in lst]).value_counts()
top_categories = category_counts.head(TOP_N_CATEGORIES).index.tolist()
print(f"\nTop {TOP_N_CATEGORIES} industry categories used: {top_categories}")
for category in top_categories:
    model_df[f'category_{category}'] = categories_clean.apply(lambda lst: int(category in lst))

# ---- 4c. Early funding signals (Screening ONLY: these are parts of funding_total_usd, so never use them in Sizing) ----
model_df['seed_log'] = np.log1p(model_df['seed'].fillna(0))
model_df['angel_log'] = np.log1p(model_df['angel'].fillna(0))
model_df['has_seed'] = (model_df['seed'].fillna(0) > 0).astype(int)
model_df['has_angel'] = (model_df['angel'].fillna(0) > 0).astype(int)
model_df['age_missing'] = model_df['age_at_first_funding'].isna().astype(int)   # age stays NaN; the model pipeline fills it from TRAIN data

# ---- 4d. Year / era columns (kept ONLY to measure how much of the score is company age) ----
founded = model_df['founded_year_clean']
model_df['founded_year_std'] = ((founded - founded.mean()) / founded.std()).fillna(0)

def assign_economic_era(year):
    if pd.isna(year):
        return 'unknown'
    if year < 1995:
        return 'pre_dotcom'
    if year <= 2000:
        return 'dotcom_era'
    if year <= 2008:
        return 'post_crash'
    return 'recovery'

eras = founded.apply(assign_economic_era)
for era in ['dotcom_era', 'post_crash', 'recovery', 'pre_dotcom', 'unknown']:
    model_df[f'era_{era}'] = (eras == era).astype(int)

# ---- 4e. Final column lists ----
GEO_COLS = ['region_startup_density', 'city_startup_density', 'is_usa']
INDUSTRY_COLS = [f'category_{c}' for c in top_categories]
EARLY_COLS = ['seed_log', 'angel_log', 'has_seed', 'has_angel', 'age_at_first_funding', 'age_missing'] if USE_EARLY_FUNDING_FEATURES else []
YEAR_COLS = ['founded_year_std', 'era_dotcom_era', 'era_post_crash', 'era_recovery', 'era_pre_dotcom', 'era_unknown']

NO_YEAR_COLS = GEO_COLS + INDUSTRY_COLS + EARLY_COLS      # the HONEST feature set (main results)
WITH_YEAR_COLS = NO_YEAR_COLS + YEAR_COLS                 # diagnostic only
FEATURE_SETS = {'no_years': NO_YEAR_COLS, 'with_years': WITH_YEAR_COLS}

# ---- 4f. Safety checks ----
FORBIDDEN = ['status', 'success', 'target', 'startup_class', 'in_fair_cohort', 'funding_total_usd', 'funding_clean',
             'funding_rounds', 'last_funding_at', 'venture', 'private_equity', 'debt_financing', 'post_ipo_equity',
             'post_ipo_debt', 'secondary_market', 'undisclosed', 'convertible_note', 'grant'] + ['round_A'] + LATER_ROUNDS
leaky = [c for c in WITH_YEAR_COLS if c in FORBIDDEN]
assert not leaky, f"Leaky columns in inputs: {leaky}"
assert model_df[[c for c in WITH_YEAR_COLS if c != 'age_at_first_funding']].isna().sum().sum() == 0, "Unexpected missing values"
print(f"\nFeatures: {len(NO_YEAR_COLS)} honest features ({len(GEO_COLS)} geography, {len(INDUSTRY_COLS)} industry, {len(EARLY_COLS)} early funding) "
      f"+ {len(YEAR_COLS)} year columns used only for the diagnostic")
print(f"Leakage check passed. Modelling rows: {len(model_df):,}")


###############    5. Train / test split     ###################
# One stratified split. Everything that is "learned" later (imputing, scaling) happens INSIDE the model
# pipelines, so it only ever sees training rows.

X_all = model_df[WITH_YEAR_COLS]
y_all = model_df['target']
ids = model_df['permalink']

X_train_all, X_test_all, y_train, y_test = train_test_split(
    X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all
)
X_train = X_train_all[NO_YEAR_COLS]
X_test = X_test_all[NO_YEAR_COLS]

print(f"\nTrain: {len(X_train):,} rows, success rate {y_train.mean()*100:.2f}%")
print(f"Test:  {len(X_test):,} rows, success rate {y_test.mean()*100:.2f}%")

# Time-aware masks (used in the robustness check at the end)
first_year = model_df['first_funding_year']
time_train_mask = first_year <= TIME_SPLIT_LAST_TRAIN_YEAR
time_test_mask = ~time_train_mask


###############    6. Saving processed data (with company ids, so Sizing can reuse the same split)     ###################
print("\nSaving processed data")
X_train_all.assign(permalink=ids.loc[X_train_all.index]).to_csv(os.path.join(PROCESSED_DIR, 'X_train.csv'), index=False)
X_test_all.assign(permalink=ids.loc[X_test_all.index]).to_csv(os.path.join(PROCESSED_DIR, 'X_test.csv'), index=False)
y_train.to_csv(os.path.join(PROCESSED_DIR, 'y_train.csv'), index=False)
y_test.to_csv(os.path.join(PROCESSED_DIR, 'y_test.csv'), index=False)

split_ids = pd.concat([
    pd.DataFrame({'permalink': ids.loc[X_train.index], 'set': 'train'}),
    pd.DataFrame({'permalink': ids.loc[X_test.index], 'set': 'test'}),
])
split_ids['first_funding_year'] = first_year.loc[split_ids.index].values
split_ids['target'] = y_all.loc[split_ids.index].values
split_ids.to_csv(os.path.join(PROCESSED_DIR, 'split_ids.csv'), index=False)
model_df[['permalink'] + WITH_YEAR_COLS + ['target']].to_csv(os.path.join(PROCESSED_DIR, 'startup_data_processed.csv'), index=False)
print(f"Saved to {PROCESSED_DIR}: X_train.csv, X_test.csv, y_train.csv, y_test.csv, split_ids.csv, startup_data_processed.csv")


###############################################################################
# MODELLING
###############################################################################

cv_strategy = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
SCORING = 'roc_auc'      # while tuning: rank-quality, not tied to any cut-off

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def top10_lift(y_true, score):
    """How much better is the top 10% of our ranking than picking at random? (1.0 = no better)"""
    y_true = np.asarray(y_true)
    k = int(0.10 * len(score))
    top = np.argsort(-np.asarray(score))[:k]
    return y_true[top].mean() / y_true.mean()

def get_score(model, X):
    """Probability of success if the model has one, otherwise the SVM decision score (fine for ranking)."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)

def oof_threshold(model, X, y):
    """Cut-off that maximises F1 on out-of-fold TRAINING scores. The test set is never touched."""
    method = 'predict_proba' if hasattr(model, 'predict_proba') else 'decision_function'
    oof = cross_val_predict(clone(model), X, y, cv=cv_strategy, method=method, n_jobs=-1)
    if oof.ndim == 2:
        oof = oof[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return thr[np.argmax(f1[:-1])]

def metric_row(name, y_true, score, threshold=None, pred=None):
    row = {'Model': name,
           'AUC-ROC': roc_auc_score(y_true, score),
           'PR-AUC': average_precision_score(y_true, score),
           'Top10%-Lift': top10_lift(y_true, score)}
    if pred is None:
        pred = (score >= threshold).astype(int)
    row.update({'Precision': precision_score(y_true, pred, zero_division=0),
                'Recall': recall_score(y_true, pred, zero_division=0),
                'F1-Score': f1_score(y_true, pred, zero_division=0),
                'Accuracy': accuracy_score(y_true, pred),
                'Threshold': threshold if threshold is not None else np.nan})
    return row, pred

def make_pipe(model, scale=True, impute=True):
    """Imputer + scaler sit INSIDE the pipeline: they learn from training rows only (also inside every CV fold)."""
    steps = []
    if impute:
        steps.append(('impute', SimpleImputer(strategy='median')))    # only age_at_first_funding can be missing
    if scale:
        steps.append(('scale', StandardScaler()))
    steps.append(('model', model))
    return Pipeline(steps)

train_ratio = (y_train == 0).sum() / (y_train == 1).sum()
print(f"\nTraining class ratio (not success : success) = {train_ratio:.2f} : 1")

fitted, test_scores, test_preds, result_rows = {}, {}, {}, []

def finish_model(name, best):
    """Common steps after tuning: choose cut-off on train OOF, score the test set once, store everything."""
    thr = oof_threshold(best, X_train, y_train)
    score = get_score(best, X_test)
    row, pred = metric_row(name, y_test, score, threshold=thr)
    fitted[name], test_scores[name], test_preds[name] = best, score, pred
    result_rows.append(row)
    print(f"{name}: AUC {row['AUC-ROC']:.3f} | PR-AUC {row['PR-AUC']:.3f} | top-10% lift {row['Top10%-Lift']:.2f}x | "
          f"cut-off {thr:.3f} -> precision {row['Precision']:.3f}, recall {row['Recall']:.3f}, F1 {row['F1-Score']:.3f}")


###############     1. Baselines (models that learn nothing)    ###################
print("\n" + "=" * 70 + "\nBASELINES\n" + "=" * 70)
baseline_rows = []
for label, dummy in [('Baseline: always majority', DummyClassifier(strategy='most_frequent')),
                     ('Baseline: random by class mix', DummyClassifier(strategy='stratified', random_state=RANDOM_STATE)),
                     ('Baseline: always success', DummyClassifier(strategy='constant', constant=1))]:
    dummy.fit(X_train, y_train)
    row, _ = metric_row(label, y_test, dummy.predict_proba(X_test)[:, 1], pred=dummy.predict(X_test))
    baseline_rows.append(row)
baseline_df = pd.DataFrame(baseline_rows)
print(baseline_df.round(3).to_string(index=False))
ALWAYS_SUCCESS_F1 = float(baseline_df.loc[baseline_df['Model'] == 'Baseline: always success', 'F1-Score'].iloc[0])
print(f"\nCareful: saying 'success' for EVERY company already gives F1 = {ALWAYS_SUCCESS_F1:.3f}. "
      f"So F1 alone cannot show that a model is good. Use AUC, PR-AUC and lift.")


###############     2. MODEL 1: Logistic Regression    ###################
print("\n" + "=" * 70 + "\nMODEL 1: Logistic Regression\n" + "=" * 70)
# Why: simple, fast, and its coefficients can be explained. L2 only (L1 is not needed for ~40 features).
lr_param_grid = {
    'model__C': [0.001, 0.01, 0.1, 1, 10, 100],
    'model__class_weight': [None, 'balanced'],
}
lr_search = GridSearchCV(
    make_pipe(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    lr_param_grid, cv=cv_strategy, scoring=SCORING, n_jobs=-1
)
lr_search.fit(X_train, y_train)
print("Best parameters:", lr_search.best_params_, f"| CV AUC {lr_search.best_score_:.3f}")
lr_best = lr_search.best_estimator_
finish_model('Logistic Regression', lr_best)


###############     3. MODEL 2: SVM with RBF kernel    ###################
print("\n" + "=" * 70 + "\nMODEL 2: SVM (RBF)\n" + "=" * 70)
# Why: can learn curved boundaries. SVMs are slow, so the settings are tuned on a 5,000-row sample
# and the best setting is then refitted on ALL training rows.
svm_pipe = make_pipe(SVC(kernel='rbf', cache_size=1000, random_state=RANDOM_STATE))
svm_param_grid = {
    'model__C': [0.5, 1, 2, 5],
    'model__gamma': ['scale', 0.01, 0.05, 0.1],
    'model__class_weight': [None, 'balanced'],
}
if len(X_train) > 8000:
    sub_idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=5000, random_state=RANDOM_STATE).split(X_train, y_train))
    X_svm_sub, y_svm_sub = X_train.iloc[sub_idx], y_train.iloc[sub_idx]
    print(f"Tuning on a stratified sample of 5,000 of {len(X_train):,} training rows")
else:
    X_svm_sub, y_svm_sub = X_train, y_train
svm_search = GridSearchCV(svm_pipe, svm_param_grid, cv=cv_strategy, scoring=SCORING, n_jobs=-1)
svm_search.fit(X_svm_sub, y_svm_sub)
print("Best parameters:", svm_search.best_params_, f"| CV AUC (on the sample) {svm_search.best_score_:.3f}")
svm_best = clone(svm_pipe).set_params(**svm_search.best_params_).fit(X_train, y_train)    # refit on the full training set
finish_model('SVM (RBF)', svm_best)


###############     4. MODEL 3: XGBoost    ###################
print("\n" + "=" * 70 + "\nMODEL 3: XGBoost\n" + "=" * 70)
# Why: usually the strongest model on tabular data; handles missing values and curved effects itself.
# scale_pos_weight options come from the REAL class ratio of the training set (no guessed numbers).
spw_options = sorted({1.0, float(round(train_ratio, 2)), float(round(2 * train_ratio, 2))})
xgb_param_grid = {
    'model__n_estimators': [100, 200, 300],
    'model__max_depth': [3, 4, 5],
    'model__learning_rate': [0.01, 0.05, 0.1],
    'model__subsample': [0.8, 0.9, 1.0],
    'model__colsample_bytree': [0.8, 0.9, 1.0],
    'model__scale_pos_weight': spw_options,
}
print("scale_pos_weight options:", spw_options)
xgb_random = RandomizedSearchCV(
    make_pipe(xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss', n_jobs=1), scale=False, impute=False),
    xgb_param_grid, n_iter=N_ITER_XGB, cv=cv_strategy, scoring=SCORING, n_jobs=-1, random_state=RANDOM_STATE
)
xgb_random.fit(X_train, y_train)
print("Best parameters:", xgb_random.best_params_, f"| CV AUC {xgb_random.best_score_:.3f}")
xgb_best = xgb_random.best_estimator_
finish_model('XGBoost', xgb_best)


###############     5. MODEL 4: MLP (neural network)    ###################
print("\n" + "=" * 70 + "\nMODEL 4: MLP Neural Net\n" + "=" * 70)
# Why: a small neural network can learn combinations of features. Needs scaled inputs (done in the pipeline).
# The old problem (it predicted "not success" for everyone at cut-off 0.5) is solved by the common
# cut-off rule: the cut-off comes from training out-of-fold scores, the same way as for every other model.
mlp_param_dist = {
    'model__hidden_layer_sizes': [(64,), (64, 32), (128, 64), (128, 64, 32)],
    'model__activation': ['relu', 'tanh'],
    'model__alpha': [0.0001, 0.001, 0.01, 0.1],
    'model__learning_rate_init': [0.001, 0.005, 0.01],
    'model__batch_size': [64, 128, 256],
}
mlp_random = RandomizedSearchCV(
    make_pipe(MLPClassifier(solver='adam', max_iter=300, early_stopping=True, validation_fraction=0.1,
                            n_iter_no_change=15, random_state=RANDOM_STATE)),
    mlp_param_dist, n_iter=N_ITER_MLP, cv=cv_strategy, scoring=SCORING, n_jobs=-1, random_state=RANDOM_STATE
)
mlp_random.fit(X_train, y_train)
print("Best parameters:", mlp_random.best_params_, f"| CV AUC {mlp_random.best_score_:.3f}")
mlp_best = mlp_random.best_estimator_
finish_model('MLP Neural Net', mlp_best)

MODEL_NAMES = ['Logistic Regression', 'SVM (RBF)', 'XGBoost', 'MLP Neural Net']


###############     6. Model comparison (replaces "Academic Validation")    ###################
print("\n" + "=" * 70 + "\nMODEL COMPARISON (test set, honest features: no year columns)\n" + "=" * 70)
results_df = pd.concat([pd.DataFrame(result_rows), baseline_df]).reset_index(drop=True)
print(results_df.round(3).to_string(index=False))

models_only = results_df[results_df['Model'].isin(MODEL_NAMES)]
best_auc_row = models_only.loc[models_only['AUC-ROC'].idxmax()]
best_lift_row = models_only.loc[models_only['Top10%-Lift'].idxmax()]
best_model_name = best_auc_row['Model']
print(f"\nBEST BY AUC (ranking quality):   {best_auc_row['Model']}  AUC = {best_auc_row['AUC-ROC']:.3f}")
print(f"BEST BY TOP-10% LIFT:            {best_lift_row['Model']}  lift = {best_lift_row['Top10%-Lift']:.2f}x")
spread = models_only['AUC-ROC'].max() - models_only['AUC-ROC'].min()
print(f"AUC spread between best and worst model: {spread:.3f}"
      + ("  -> the models are practically tied; do not claim a clear winner." if spread < 0.02 else ""))
beaten = models_only[models_only['F1-Score'] > ALWAYS_SUCCESS_F1]['Model'].tolist()
print("Models whose F1 beats 'always success':", beaten if beaten else "none (so judge them by AUC, PR-AUC and lift)")

# Diagnostic 1: the SAME tuned models, but with the year/era columns added
print("\nDIAGNOSTIC A: how much does company age add? (same settings, year columns added; threshold-free metrics only)")
years_rows = []
for name in MODEL_NAMES:
    m_years = clone(fitted[name]).fit(X_train_all[WITH_YEAR_COLS], y_train)
    s_years = get_score(m_years, X_test_all[WITH_YEAR_COLS])
    years_rows.append({'Model': name,
                       'AUC no years': roc_auc_score(y_test, test_scores[name]),
                       'AUC with years': roc_auc_score(y_test, s_years),
                       'Lift no years': top10_lift(y_test, test_scores[name]),
                       'Lift with years': top10_lift(y_test, s_years)})
years_df = pd.DataFrame(years_rows).assign(**{'AUC gain from years': lambda t: t['AUC with years'] - t['AUC no years']})
print(years_df.round(3).to_string(index=False))

# Diagnostic 2: time-aware test. Train on early companies, test on later ones.
print(f"\nDIAGNOSTIC B: time-aware test (train first-funded <= {TIME_SPLIT_LAST_TRAIN_YEAR}, test {TIME_SPLIT_LAST_TRAIN_YEAR+1}-{COHORT_END}; no year columns)")
Xt_tr, yt_tr = X_all.loc[time_train_mask, NO_YEAR_COLS], y_all[time_train_mask]
Xt_te, yt_te = X_all.loc[time_test_mask, NO_YEAR_COLS], y_all[time_test_mask]
print(f"train n={len(yt_tr):,} (success {yt_tr.mean()*100:.1f}%) | test n={len(yt_te):,} (success {yt_te.mean()*100:.1f}%)")
time_rows = []
for name in MODEL_NAMES:
    m_time = clone(fitted[name]).fit(Xt_tr, yt_tr)
    s_time = get_score(m_time, Xt_te)
    time_rows.append({'Model': name, 'AUC time-aware': roc_auc_score(yt_te, s_time),
                      'PR-AUC': average_precision_score(yt_te, s_time), 'PR-AUC baseline (=success rate)': yt_te.mean(),
                      'Top10%-Lift': top10_lift(yt_te, s_time)})
time_df = pd.DataFrame(time_rows)
print(time_df.round(3).to_string(index=False))
print("Reading: if AUC stays close to the random-split AUC, the model is not just memorising the era.")
print("Note: the success rate itself falls for later cohorts (less time to reach Series B) - mention this as a limitation.")


###############     7. Feature importance    ###################
print("\n" + "=" * 70 + "\nFEATURE IMPORTANCE\n" + "=" * 70)
feature_importance = pd.DataFrame({
    'feature': NO_YEAR_COLS,
    'importance': xgb_best.named_steps['model'].feature_importances_
}).sort_values('importance', ascending=False)

print("Top 15 Most Important Features (XGBoost):")
for i, (_, row) in enumerate(feature_importance.head(15).iterrows(), 1):
    print(f"{i:2d}. {row['feature']:<28} {row['importance']:.4f}")

geo_importance = feature_importance[feature_importance['feature'].isin(GEO_COLS)]['importance'].sum()
industry_importance = feature_importance[feature_importance['feature'].isin(INDUSTRY_COLS)]['importance'].sum()
early_importance = feature_importance[feature_importance['feature'].isin(EARLY_COLS)]['importance'].sum()
print("\nFeature importance by category:")
print(f"- Geographic features:     {geo_importance:.3f}")
print(f"- Industry features:       {industry_importance:.3f}")
print(f"- Early-funding features:  {early_importance:.3f}")

# Logistic Regression coefficients are on STANDARDISED features, so their sizes can be compared with each other
lr_coef = pd.DataFrame({
    'feature': NO_YEAR_COLS,
    'coefficient': lr_best.named_steps['model'].coef_[0]
}).sort_values('coefficient', key=abs, ascending=False)
print("\nLogistic Regression - top 20 features by absolute coefficient (+ raises success odds):")
for i, (_, row) in enumerate(lr_coef.head(20).iterrows(), 1):
    sign = "+" if row['coefficient'] > 0 else "-"
    print(f"{i:2d}. {row['feature']:<28} {sign}{abs(row['coefficient']):.4f}")


###############     8. Confusion matrices and classification reports    ###################
print("\n" + "=" * 70 + "\nCONFUSION MATRICES (cut-off chosen on training out-of-fold scores)\n" + "=" * 70)
for name in MODEL_NAMES:
    predictions = test_preds[name]
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()
    print(f"\n{name.upper()}:")
    print(f"  True Negatives:  {tn:5d}  |  False Positives: {fp:5d}")
    print(f"  False Negatives: {fn:5d}  |  True Positives:  {tp:5d}")
    print(f"  Accuracy: {(tp + tn) / (tp + tn + fp + fn):.3f} | Sensitivity (Recall): {tp / (tp + fn):.3f} | "
          f"Specificity: {tn / (tn + fp):.3f} | Precision: {(tp / (tp + fp)) if (tp + fp) else float('nan'):.3f}")
    print(classification_report(y_test, predictions, target_names=['Non-Success (0)', 'Success (1)'], digits=3, zero_division=0))

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for ax, name in zip(axes.flatten(), MODEL_NAMES):
    sns.heatmap(confusion_matrix(y_test, test_preds[name]), annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Non-Success', 'Success'], yticklabels=['Non-Success', 'Success'],
                annot_kws={'size': 13, 'weight': 'bold'}, ax=ax)
    ax.set_title(name, fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.suptitle('Confusion Matrices (test set)', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
plt.show()


###############     9. Cross-validation stability (AUC)    ###################
print("\n" + "=" * 70 + "\nCROSS-VALIDATION STABILITY (3-fold, AUC, on the training set)\n" + "=" * 70)
# Note: the settings were tuned on these same rows, so this is a stability check, not a fresh test.
def cv_stability_check(model, X, y, model_name):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(clone(model), X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    print(f"{model_name}: folds {[f'{s:.3f}' for s in scores]} | mean {scores.mean():.3f} ± {scores.std():.3f}")
    return scores

cv_scores = {name: cv_stability_check(fitted[name], X_train, y_train, name) for name in MODEL_NAMES}
cv_summary_df = pd.DataFrame({
    'Model': MODEL_NAMES,
    'Fold 1 AUC': [cv_scores[n][0] for n in MODEL_NAMES],
    'Fold 2 AUC': [cv_scores[n][1] for n in MODEL_NAMES],
    'Fold 3 AUC': [cv_scores[n][2] for n in MODEL_NAMES],
    'Mean AUC': [cv_scores[n].mean() for n in MODEL_NAMES],
    'Std Dev (±)': [cv_scores[n].std() for n in MODEL_NAMES],
    'Range': [cv_scores[n].max() - cv_scores[n].min() for n in MODEL_NAMES],
})
print(cv_summary_df.round(3).to_string(index=False))


###############     10. Figures    ###################
print("\nCreating figures")

# 1. Metrics per model, with the "learns nothing" lines
metrics = ['AUC-ROC', 'PR-AUC', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(MODEL_NAMES)); width = 0.16
fig, ax = plt.subplots(figsize=(13, 7))
for i, metric in enumerate(metrics):
    ax.bar(x + i * width, [float(models_only.loc[models_only['Model'] == m, metric].iloc[0]) for m in MODEL_NAMES],
           width, label=metric, alpha=0.88)
ax.axhline(0.5, color='red', linestyle='--', alpha=0.7, label='AUC of a coin flip (0.5)')
ax.axhline(ALWAYS_SUCCESS_F1, color='green', linestyle='--', alpha=0.7, label="F1 of 'always success'")
ax.set_xticks(x + width * 2); ax.set_xticklabels(MODEL_NAMES, fontsize=11)
ax.set_ylabel('Score'); ax.set_ylim(0, 1)
ax.set_title('Model Performance (test set, honest features)', fontsize=14, fontweight='bold')
ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left'); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, 'model_comparison_metrics.png'), dpi=300, bbox_inches='tight'); plt.show()

# 2. AUC under three settings: honest / time-aware / with year columns
x = np.arange(len(MODEL_NAMES)); width = 0.26
fig, ax = plt.subplots(figsize=(11, 6))
b1 = ax.bar(x - width, years_df['AUC no years'], width, label='Honest (random split, no year columns)', color='lightblue')
b2 = ax.bar(x, time_df['AUC time-aware'], width, label='Time-aware (train early, test later)', color='mediumseagreen')
b3 = ax.bar(x + width, years_df['AUC with years'], width, label='With year columns (inflated by age)', color='orange')
ax.axhline(0.5, color='red', linestyle='--', alpha=0.7, label='Coin flip')
for bars in (b1, b2, b3):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f'{b.get_height():.3f}', ha='center', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(MODEL_NAMES); ax.set_ylim(0.45, 0.85); ax.set_ylabel('AUC-ROC')
ax.set_title('How much of the score is real? (AUC)', fontsize=14, fontweight='bold')
ax.legend(loc='upper left', fontsize=9); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, 'auc_honest_vs_time_vs_years.png'), dpi=300, bbox_inches='tight'); plt.show()

# 3. Top-10% lift
fig, ax = plt.subplots(figsize=(9, 5))
lifts = [float(models_only.loc[models_only['Model'] == m, 'Top10%-Lift'].iloc[0]) for m in MODEL_NAMES]
bars = ax.bar(MODEL_NAMES, lifts, color='steelblue', alpha=0.9)
ax.axhline(1.0, color='red', linestyle='--', label='Random picking (1.0x)')
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f'{b.get_height():.2f}x', ha='center', fontweight='bold')
ax.set_ylabel('Lift'); ax.set_title('If we shortlist the top 10%: how much better than random?', fontsize=13, fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, 'top10_lift.png'), dpi=300, bbox_inches='tight'); plt.show()

# 4. Feature importance (top 15)
plt.figure(figsize=(12, 7))
top_features = feature_importance.head(15)
plt.barh(range(len(top_features)), top_features['importance'], color='skyblue', alpha=0.9, edgecolor='gray')
plt.yticks(range(len(top_features)), top_features['feature'], fontsize=10)
plt.xlabel('Feature Importance'); plt.gca().invert_yaxis()
plt.title('Top 15 Most Important Features (XGBoost)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='x'); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'feature_importance_xgboost.png'), dpi=300, bbox_inches='tight'); plt.show()

# 5. Importance by category
category_values = {'Industry': industry_importance, 'Geographic': geo_importance, 'Early funding': early_importance}
category_values = {k: v for k, v in category_values.items() if v > 0}
plt.figure(figsize=(8, 7))
plt.pie(list(category_values.values()), labels=list(category_values.keys()), autopct='%1.1f%%', startangle=90,
        colors=['#66b3ff', '#99ff99', '#ffcc99'][:len(category_values)], wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
plt.title('Feature Importance by Category (XGBoost)', fontsize=14, fontweight='bold'); plt.axis('equal')
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, 'feature_importance_by_category.png'), dpi=300, bbox_inches='tight'); plt.show()

# 6. CV stability
plt.figure(figsize=(9, 5))
pd.DataFrame(cv_scores).boxplot(patch_artist=True, boxprops=dict(facecolor='lightblue'))
plt.title('3-Fold Cross-Validation AUC Stability', fontsize=12); plt.ylabel('AUC-ROC')
plt.grid(axis='y', linestyle=':', alpha=0.7); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'cv_stability.png'), dpi=300, bbox_inches='tight'); plt.show()


###############     11. Saving models and results    ###################
print("\nSaving Models and Results")
joblib.dump(lr_best, os.path.join(MODELS_DIR, 'logistic_regression_best.pkl'))
joblib.dump(svm_best, os.path.join(MODELS_DIR, 'svm_rbf_best.pkl'))
joblib.dump(xgb_best, os.path.join(MODELS_DIR, 'xgboost_best.pkl'))
joblib.dump(mlp_best, os.path.join(MODELS_DIR, 'mlp_best.pkl'))

results_df.to_csv(os.path.join(MODELS_DIR, 'model_comparison.csv'), index=False)
years_df.to_csv(os.path.join(MODELS_DIR, 'diagnostic_years_vs_no_years.csv'), index=False)
time_df.to_csv(os.path.join(MODELS_DIR, 'diagnostic_time_aware.csv'), index=False)
cv_summary_df.to_csv(os.path.join(MODELS_DIR, 'cv_stability.csv'), index=False)
feature_importance.to_csv(os.path.join(MODELS_DIR, 'feature_importance_xgboost.csv'), index=False)
lr_coef.to_csv(os.path.join(MODELS_DIR, 'logistic_coefficients.csv'), index=False)
print(f"Models, tables and figures saved to {MODELS_DIR}")

print("\nDONE. Objective 1 is finished. For Sizing: reuse split_ids.csv, and do NOT use seed/angel/venture/round columns as inputs.")



###############################################################################
# OBJECTIVE 2 - SIZING 
###############################################################################

import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


###############################################################################
# SETTINGS  (change things here, nowhere else)
###############################################################################

PROCESSED_DIR = os.path.join(BASE_DIR, "outputs", "processed_data")
SPLIT_FILE = os.path.join(PROCESSED_DIR, "split_ids.csv")                  # written by the Screening part
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
FIG_DIR = os.path.join(MODELS_DIR, "figures_sizing")
for folder in (MODELS_DIR, FIG_DIR):
    os.makedirs(folder, exist_ok=True)

SEED = 42
TEST_SIZE = 0.20                 # used only if split_ids.csv is missing
VAL_SIZE = 0.20                  # share of the training rows kept for early stopping / model selection
CAP_PERCENTILE = 99              # winsorise the TRAINING target at this percentile
USE_STAGE_FEATURE = True         # funding_rounds = "how many rounds so far" (stage). See notes at the end.
FAST_DEBUG = False               # True = tiny search / few epochs, only to test that the script runs

N_ITER_XGB = 5 if FAST_DEBUG else 25
ANN_MAX_EPOCHS = 5 if FAST_DEBUG else 150

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("=" * 70)
print("OBJECTIVE 2: STARTUP INVESTMENT SIZING (Baseline vs XGBoost vs ANN)")
print("=" * 70)


###############################################################################
# 1. LOAD AND CLEAN
###############################################################################

df = pd.read_csv(DATA_FILE, encoding="latin1", low_memory=False)
df.columns = df.columns.str.strip()          # some headers have stray spaces (' market ', ...)
print(f"Raw shape: {df.shape}")

# Same company = same permalink (companies that only share a NAME are different companies)
df = df[df["permalink"].notna()].drop_duplicates(subset="permalink", keep="first").copy()


def clean_money(series):
    """'17,50,000' / ' - ' / '$1,000' -> number (or NaN)."""
    s = (series.astype(str).str.strip()
         .str.replace(",", "", regex=False).str.replace("$", "", regex=False)
         .replace(["-", "", "nan", "None", "<NA>"], np.nan))
    return pd.to_numeric(s, errors="coerce")


df["funding_total_usd"] = clean_money(df["funding_total_usd"])
df_sizing = df[df["funding_total_usd"].notna() & (df["funding_total_usd"] > 0)].copy()
print(f"Startups with valid positive funding: {len(df_sizing):,}")

f = df_sizing["funding_total_usd"]
print("Funding percentiles (USD): " + ", ".join(f"p{p}={np.percentile(f, p):,.0f}" for p in (5, 25, 50, 75, 95, 99)))


###############################################################################
# 2. FEATURE ENGINEERING  (no funding-amount columns, see header)
###############################################################################

# ---- 2a. Dates (impossible values become missing, plus a "was missing" flag) ----
df_sizing["founded_at"] = pd.to_datetime(df_sizing["founded_at"], errors="coerce")
df_sizing["first_funding_at"] = pd.to_datetime(df_sizing["first_funding_at"], errors="coerce")

founded_year = df_sizing["founded_year"].fillna(df_sizing["founded_at"].dt.year)
df_sizing["founded_year"] = founded_year.where(founded_year >= 1900)
df_sizing["founded_missing"] = df_sizing["founded_year"].isna().astype(int)

df_sizing["first_funding_year"] = df_sizing["first_funding_at"].dt.year
df_sizing.loc[df_sizing["first_funding_year"] < 1990, "first_funding_year"] = np.nan
df_sizing["first_funding_month"] = df_sizing["first_funding_at"].dt.month

lag = (df_sizing["first_funding_at"] - df_sizing["founded_at"]).dt.days / 30.44
df_sizing["funding_lag_months"] = lag.clip(lower=0, upper=120)          # stays NaN when unknown
df_sizing["lag_missing"] = df_sizing["funding_lag_months"].isna().astype(int)

# ---- 2b. Geography: how crowded is the region / city (company counts only, no outcomes) ----
def density_tiers(counts, n_tiers=5):
    return pd.qcut(counts.rank(method="first"), q=n_tiers, labels=range(1, n_tiers + 1)).astype(float)


df_sizing["region_density"] = df_sizing["region"].map(density_tiers(df_sizing["region"].value_counts()))
df_sizing["city_density"] = df_sizing["city"].map(density_tiers(df_sizing["city"].value_counts()))
df_sizing["is_usa"] = (df_sizing["country_code"] == "USA").astype(int)

# ---- 2c. Industry ----
df_sizing["primary_category"] = (df_sizing["category_list"].fillna("Unknown").str.strip("|")
                                 .str.split("|").str[0].str.strip().replace("", "Unknown"))
df_sizing["market"] = df_sizing["market"].astype(str).str.strip().str.lower().replace(["nan", ""], "unknown")
df_sizing["country_code"] = df_sizing["country_code"].fillna("UNKNOWN")
df_sizing["n_categories"] = df_sizing["category_list"].fillna("").apply(
    lambda s: len([c for c in s.split("|") if c.strip()]))

# ---- 2d. Stage indicator (switch) ----
df_sizing["funding_rounds"] = pd.to_numeric(df_sizing["funding_rounds"], errors="coerce")

BASE_NUMERIC = ["founded_year", "founded_missing", "first_funding_year", "first_funding_month",
                "funding_lag_months", "lag_missing", "region_density", "city_density",
                "is_usa", "n_categories"]
CATEGORICAL = ["primary_category", "market", "country_code"]

FORBIDDEN = ["funding_total_usd", "seed", "venture", "angel", "grant", "private_equity", "debt_financing",
             "equity_crowdfunding", "convertible_note", "post_ipo_equity", "post_ipo_debt",
             "secondary_market", "product_crowdfunding", "undisclosed", "last_funding_at",
             "round_A", "round_B", "round_C", "round_D", "round_E", "round_F", "round_G", "round_H"]
assert not [c for c in BASE_NUMERIC + CATEGORICAL + ["funding_rounds"] if c in FORBIDDEN], "Leaky column used!"
print("Leakage check passed (no funding-amount columns used as inputs).")


def get_feature_lists(use_stage):
    num = BASE_NUMERIC + (["funding_rounds"] if use_stage else [])
    return num, CATEGORICAL


###############################################################################
# 3. SPLIT  (reuse Screening split where possible)
###############################################################################

all_rows = df_sizing.copy()
y_all = all_rows["funding_total_usd"]

if os.path.exists(SPLIT_FILE):
    split_ids = pd.read_csv(SPLIT_FILE).drop_duplicates("permalink")
    assigned = all_rows["permalink"].map(split_ids.set_index("permalink")["set"])
    unseen = assigned.isna().values
    rng = np.random.RandomState(SEED)
    fill = np.where(rng.rand(unseen.sum()) < TEST_SIZE, "test", "train")
    assigned = assigned.astype(object)
    assigned[unseen] = fill
    is_test = (assigned == "test").values
    print(f"Split reused from Screening: {int((~unseen).sum()):,} companies matched, "
          f"{int(unseen.sum()):,} assigned randomly")
    train_full_idx, test_idx = all_rows.index[~is_test], all_rows.index[is_test]
else:
    print("split_ids.csv not found -> plain random split")
    train_full_idx, test_idx = train_test_split(all_rows.index, test_size=TEST_SIZE, random_state=SEED)

train_idx, val_idx = train_test_split(train_full_idx, test_size=VAL_SIZE, random_state=SEED)

# Target: cap on TRAIN only, then log1p. Test stays uncapped.
cap_value = np.percentile(y_all.loc[train_idx], CAP_PERCENTILE)
y_train = y_all.loc[train_idx]
y_val = y_all.loc[val_idx]
y_test = y_all.loc[test_idx]
y_train_log = np.log1p(y_train.clip(upper=cap_value)).values
y_val_log = np.log1p(y_val.clip(upper=cap_value)).values
y_test_log = np.log1p(y_test).values
y_test_actual = y_test.values

print(f"Train: {len(train_idx):,} | Validation: {len(val_idx):,} | Test: {len(test_idx):,} "
      f"(train target capped at ${cap_value:,.0f}; test uncapped)")


###############################################################################
# 4. PREPROCESSING  (fitted on TRAIN only)
###############################################################################

def build_matrices(use_stage):
    """Fit the preprocessor on train rows and return encoded train / val / test matrices."""
    num_feats, cat_feats = get_feature_lists(use_stage)
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_feats),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=25, sparse_output=False), cat_feats),
    ])
    cols = num_feats + cat_feats
    A = all_rows[cols]
    Xtr = np.asarray(prep.fit_transform(A.loc[train_idx]), dtype=np.float32)
    Xva = np.asarray(prep.transform(A.loc[val_idx]), dtype=np.float32)
    Xte = np.asarray(prep.transform(A.loc[test_idx]), dtype=np.float32)
    return prep, Xtr, Xva, Xte, num_feats, cat_feats


preprocessor, X_train_p, X_val_p, X_test_p, numerical_features, categorical_features = build_matrices(USE_STAGE_FEATURE)
print(f"Encoded matrix width: {X_train_p.shape[1]} columns | stage feature (funding_rounds): {USE_STAGE_FEATURE}")


###############################################################################
# 5. EVALUATION HELPERS
###############################################################################

# Funding bands = quintiles of the TRAINING funding (so a random guess is right 20% of the time)
BAND_EDGES = np.percentile(y_train, [20, 40, 60, 80])


def money(v):
    return f"${v/1e6:.1f}M" if v >= 1e6 else f"${v/1e3:.0f}K"


BAND_LABELS = ([f"< {money(BAND_EDGES[0])}"]
               + [f"{money(BAND_EDGES[i])} - {money(BAND_EDGES[i + 1])}" for i in range(3)]
               + [f"> {money(BAND_EDGES[3])}"])


def to_band(usd):
    return np.searchsorted(BAND_EDGES, usd)


def within_factor(actual, pred, factor):
    return float(np.mean((pred >= actual / factor) & (pred <= actual * factor)) * 100)


def evaluate(name, pred_log):
    """Every metric for one model, from its LOG-scale predictions on the test set."""
    pred_usd = np.maximum(np.expm1(pred_log), 0)
    a_band, p_band = to_band(y_test_actual), to_band(pred_usd)
    return {
        "Model": name,
        "RMSLE": float(np.sqrt(np.mean((y_test_log - pred_log) ** 2))),
        "R2 (log)": float(r2_score(y_test_log, pred_log)),
        "Within 2x %": within_factor(y_test_actual, pred_usd, 2),
        "Within 3x %": within_factor(y_test_actual, pred_usd, 3),
        "Band exact %": float(np.mean(p_band == a_band) * 100),
        "Band +-1 %": float(np.mean(np.abs(p_band - a_band) <= 1) * 100),
        "MAE (USD)": float(mean_absolute_error(y_test_actual, pred_usd)),
        "RMSE (USD)": float(np.sqrt(mean_squared_error(y_test_actual, pred_usd))),
        "R2 (USD)": float(r2_score(y_test_actual, pred_usd)),
    }


###############################################################################
# 6. BASELINE  (a model that learns nothing: always predicts the typical funding)
###############################################################################

print("\n" + "=" * 70 + "\nBASELINES\n" + "=" * 70)
median_log = float(np.median(y_train_log))
pred_log = {"Naive median baseline": np.full(len(y_test_log), median_log)}
print("Naive median baseline ready (predicts the median training funding for every company).")


###############################################################################
# 7. MODEL 1: XGBOOST REGRESSOR  (tuned + early stopping)
###############################################################################

print("\n" + "=" * 70 + "\nMODEL 1: XGBOOST REGRESSOR\n" + "=" * 70)

xgb_param_dist = {
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.85, 1.0],
    "min_child_weight": [1, 3, 5, 10],
    "reg_lambda": [1.0, 2.0, 5.0, 10.0],
}
xgb_search = RandomizedSearchCV(
    XGBRegressor(n_estimators=450, objective="reg:squarederror", base_score=median_log,
                 tree_method="hist", random_state=SEED, n_jobs=1),
    xgb_param_dist, n_iter=N_ITER_XGB, cv=3, scoring="neg_root_mean_squared_error",
    n_jobs=-1, random_state=SEED, verbose=1,
)
xgb_search.fit(X_train_p, y_train_log)
print("Best XGBoost parameters:", xgb_search.best_params_)
print(f"Best CV RMSE (log scale): {-xgb_search.best_score_:.3f}")

xgb_reg = XGBRegressor(n_estimators=1500, objective="reg:squarederror", eval_metric="rmse",
                       base_score=median_log, early_stopping_rounds=40, tree_method="hist",
                       random_state=SEED, n_jobs=-1, **xgb_search.best_params_)
xgb_reg.fit(X_train_p, y_train_log, eval_set=[(X_val_p, y_val_log)], verbose=False)
print(f"XGBoost stopped at {xgb_reg.best_iteration + 1} trees (early stopping).")

pred_log["XGBoost"] = xgb_reg.predict(X_test_p)
xgb_val_log = xgb_reg.predict(X_val_p)


###############################################################################
# 8. MODEL 2: ANN  (Huber loss, standardised target, small config search)
###############################################################################

print("\n" + "=" * 70 + "\nMODEL 2: ARTIFICIAL NEURAL NETWORK (ANN)\n" + "=" * 70)

y_mean, y_std = float(y_train_log.mean()), float(y_train_log.std())
y_train_s = (y_train_log - y_mean) / y_std
y_val_s = (y_val_log - y_mean) / y_std


def build_ann(input_dim, units, dropout, l2):
    reg = tf.keras.regularizers.l2(l2)
    layers = [tf.keras.layers.Input(shape=(input_dim,))]
    for i, u in enumerate(units):
        layers.append(tf.keras.layers.Dense(u, activation="relu", kernel_regularizer=reg))
        layers.append(tf.keras.layers.Dropout(dropout if i < len(units) - 1 else dropout / 2))
    layers.append(tf.keras.layers.Dense(1, activation="linear"))
    model = tf.keras.Sequential(layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss=tf.keras.losses.Huber(delta=1.0), metrics=["mae"])
    return model


ann_configs = [
    {"units": (128, 64, 32), "dropout": 0.20, "l2": 1e-5},
    {"units": (256, 128, 64), "dropout": 0.30, "l2": 1e-4},
    {"units": (64, 32), "dropout": 0.10, "l2": 1e-5},
]
best_ann, best_val_loss, best_cfg = None, np.inf, None
for cfg in ann_configs:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = build_ann(X_train_p.shape[1], **cfg)
    hist = model.fit(
        X_train_p, y_train_s, validation_data=(X_val_p, y_val_s),
        epochs=ANN_MAX_EPOCHS, batch_size=128, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5)],
    )
    val_loss = float(min(hist.history["val_loss"]))
    print(f"ANN config {cfg} -> best validation loss {val_loss:.4f} ({len(hist.history['val_loss'])} epochs)")
    if val_loss < best_val_loss:
        best_ann, best_val_loss, best_cfg = model, val_loss, cfg
print("Chosen ANN config:", best_cfg)
ann_reg = best_ann


def ann_predict_log(X):
    return ann_reg.predict(X, verbose=0).ravel() * y_std + y_mean


pred_log["ANN"] = ann_predict_log(X_test_p)
ann_val_log = ann_predict_log(X_val_p)


###############################################################################
# 9. RESULTS TABLE
###############################################################################

print("\n" + "=" * 70 + "\nMODEL COMPARISON (test set)\n" + "=" * 70)
MODEL_ORDER = ["Naive median baseline", "XGBoost", "ANN"]
results = pd.DataFrame([evaluate(m, pred_log[m]) for m in MODEL_ORDER])

shown = results.copy()
for c in ["RMSLE", "R2 (log)", "R2 (USD)"]:
    shown[c] = shown[c].map(lambda v: f"{v:.3f}")
for c in ["Within 2x %", "Within 3x %", "Band exact %", "Band +-1 %"]:
    shown[c] = shown[c].map(lambda v: f"{v:.1f}")
for c in ["MAE (USD)", "RMSE (USD)"]:
    shown[c] = shown[c].map(lambda v: f"${v:,.0f}")
print(shown.to_string(index=False))
print("\nHow to read this:")
print(" - Judge the models by RMSLE, R2 (log), Within 2x/3x and the band columns (higher is better, RMSLE lower).")
print(" - Compare with the NAIVE MEDIAN row: a random band guess is right 20% of the time (exact); always guessing the\n   middle band already gives about 60% for Band +-1, so judge +-1 by how far above that row the models are.")
print(" - The USD columns are dominated by a few very large rounds and are NOT a fair yardstick here.")

ml_only = results[results["Model"].isin(["XGBoost", "ANN"])]
best_row = ml_only.loc[ml_only["RMSLE"].idxmin()]
base_row = results[results["Model"] == "Naive median baseline"].iloc[0]
print(f"\nBEST BY RMSLE: {best_row['Model']} (RMSLE {best_row['RMSLE']:.3f}, R2 log {best_row['R2 (log)']:.3f})")
print(f"Gain over naive baseline: within-2x {best_row['Within 2x %'] - base_row['Within 2x %']:+.1f} points, "
      f"band +-1 {best_row['Band +-1 %'] - base_row['Band +-1 %']:+.1f} points")
best_model_name = best_row["Model"]


###############################################################################
# 10. DIAGNOSTICS
###############################################################################

# 11a. Does the stage feature (funding_rounds) help? Same XGBoost settings, with / without it.
print("\n" + "=" * 70 + "\nDIAGNOSTIC A: effect of funding_rounds (same XGBoost settings, no tuning)\n" + "=" * 70)
diag_rows = []
for flag in (False, True):
    _, a_tr, a_va, a_te, _, _ = build_matrices(flag)
    m = XGBRegressor(n_estimators=1500, objective="reg:squarederror", eval_metric="rmse", base_score=median_log,
                     early_stopping_rounds=40, tree_method="hist", random_state=SEED, n_jobs=-1,
                     **xgb_search.best_params_)
    m.fit(a_tr, y_train_log, eval_set=[(a_va, y_val_log)], verbose=False)
    row = evaluate("XGBoost " + ("WITH funding_rounds" if flag else "WITHOUT funding_rounds"), m.predict(a_te))
    diag_rows.append({k: row[k] for k in ["Model", "RMSLE", "R2 (log)", "Within 2x %", "Within 3x %", "Band +-1 %"]})
print(pd.DataFrame(diag_rows).round(3).to_string(index=False))
print("funding_rounds says how far along the company is, so it helps. Use it only if the sizing question is\n"
      "'given the company's current stage'. Set USE_STAGE_FEATURE = False for a pure early-stage view.")

# 11b. Where does the model make its biggest errors? (by TRUE funding band)
print("\n" + "=" * 70 + "\nDIAGNOSTIC B: error by true funding band (best model)\n" + "=" * 70)
err = np.abs(y_test_log - pred_log[best_model_name])
band_df = pd.DataFrame({"True band": [BAND_LABELS[b] for b in to_band(y_test_actual)], "abs log error": err,
                        "within 2x": (np.abs(y_test_log - pred_log[best_model_name]) <= np.log(2)).astype(int) * 100})
band_summary = band_df.groupby("True band").agg(companies=("abs log error", "size"),
                                                mean_abs_log_error=("abs log error", "mean"),
                                                within_2x_pct=("within 2x", "mean")).reindex(BAND_LABELS)
print(band_summary.round(2).to_string())
print("Expect the largest errors in the smallest and biggest bands: extremes are hardest to predict.")

# 11c. Feature importance (XGBoost, gain), also grouped back to the original columns
print("\n" + "=" * 70 + "\nFEATURE IMPORTANCE (XGBoost)\n" + "=" * 70)
enc_names = [n.split("__", 1)[1] for n in preprocessor.get_feature_names_out()]
imp = pd.Series(xgb_reg.feature_importances_, index=enc_names)


def parent(name):
    for col in numerical_features + categorical_features:
        if name == col or name.startswith(col + "_"):
            return col
    return name


grouped = imp.groupby(parent).sum().sort_values(ascending=False)
print("Importance by original feature:")
print((grouped * 100).round(1).astype(str).add(" %").to_string())


###############################################################################
# 11. FIGURES
###############################################################################

print("\nCreating figures")
display_models = ["XGBoost", "ANN"]

# 12a. actual vs predicted (log scale)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, name, col in zip(axes, display_models, ["teal", "coral"]):
    ax.scatter(y_test_log, pred_log[name], alpha=0.25, s=10, color=col)
    lo, hi = min(y_test_log.min(), pred_log[name].min()), max(y_test_log.max(), pred_log[name].max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=2)
    ax.set_title(f"{name}: actual vs predicted (log scale)", fontweight="bold")
    ax.set_xlabel("Actual log(1 + funding)"); ax.set_ylabel("Predicted log(1 + funding)"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "actual_vs_predicted.png"), dpi=300, bbox_inches="tight"); plt.show()

# 12b. metric comparison (log-scale / band metrics only)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
plot_df = results.set_index("Model").loc[MODEL_ORDER]
plot_df[["Within 2x %", "Within 3x %", "Band exact %", "Band +-1 %"]].plot(kind="bar", ax=axes[0], edgecolor="black", alpha=0.9)
axes[0].axhline(20, color="gray", ls=":", label="random band guess (20%)")
axes[0].set_title("Accuracy-style metrics (higher is better)", fontweight="bold"); axes[0].set_ylabel("%")
axes[0].tick_params(axis="x", rotation=25); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis="y")
plot_df[["RMSLE"]].plot(kind="bar", ax=axes[1], color="indianred", edgecolor="black", legend=False)
axes[1].set_title("RMSLE (lower is better)", fontweight="bold"); axes[1].tick_params(axis="x", rotation=25); axes[1].grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=300, bbox_inches="tight"); plt.show()

# 12c. band confusion matrix for the best model
p_band_best = to_band(np.maximum(np.expm1(pred_log[best_model_name]), 0))
cm = confusion_matrix(to_band(y_test_actual), p_band_best, labels=range(5))
plt.figure(figsize=(8.5, 6.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=BAND_LABELS, yticklabels=BAND_LABELS)
plt.xlabel("Predicted funding band"); plt.ylabel("Actual funding band"); plt.xticks(rotation=25)
plt.title(f"Funding band confusion matrix ({best_model_name})", fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "band_confusion_matrix.png"), dpi=300, bbox_inches="tight"); plt.show()

# 12d. feature importance
plt.figure(figsize=(10, 6))
top = grouped.head(12)[::-1]
plt.barh(top.index, top.values, color="skyblue", edgecolor="gray")
plt.title("XGBoost feature importance (grouped by original column)", fontweight="bold"); plt.xlabel("Importance (gain share)")
plt.grid(alpha=0.3, axis="x"); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "feature_importance_sizing.png"), dpi=300, bbox_inches="tight"); plt.show()


###############################################################################
# 12. SAVE MODELS AND RESULTS
###############################################################################

joblib.dump(preprocessor, os.path.join(MODELS_DIR, "sizing_preprocessor.pkl"))
joblib.dump(xgb_reg, os.path.join(MODELS_DIR, "sizing_xgboost.pkl"))
ann_reg.save(os.path.join(MODELS_DIR, "sizing_ann.keras"))
joblib.dump({"y_mean": y_mean, "y_std": y_std, "best_model": best_model_name, "band_edges": BAND_EDGES,
             "use_stage_feature": USE_STAGE_FEATURE}, os.path.join(MODELS_DIR, "sizing_meta.pkl"))
results.to_csv(os.path.join(MODELS_DIR, "sizing_model_comparison.csv"), index=False)
band_summary.to_csv(os.path.join(MODELS_DIR, "sizing_error_by_band.csv"))
print(f"Models, tables and figures saved to {MODELS_DIR}")


###############################################################################
# 13. VC RECOMMENDATION ENGINE  (Screening probability + Sizing benchmark)
###############################################################################

def predict_funding(startup):
    """Predicted funding (USD) from XGBoost and ANN, plus the funding band of the better model."""
    row = pd.DataFrame([startup])
    for c in numerical_features:
        row[c] = pd.to_numeric(row.get(c, np.nan), errors="coerce")
    for c in categorical_features:
        row[c] = row.get(c, "Unknown")
        row[c] = row[c].astype(object).where(row[c].notna(), "Unknown")
    enc = np.asarray(preprocessor.transform(row[numerical_features + categorical_features]), dtype=np.float32)
    x = float(np.expm1(xgb_reg.predict(enc)[0]))
    a = float(np.expm1(ann_predict_log(enc)[0]))
    b = x if best_model_name == "XGBoost" else a        # the model with the lower RMSLE on the test set
    return {"xgb": max(x, 0.0), "ann": max(a, 0.0), "best": max(b, 0.0), "band": BAND_LABELS[int(to_band(b))]}


def vc_investment_recommendation(startup, success_probability, investor_budget=1_000_000,
                                 target_round_share=0.10, min_probability_hurdle=0.35):
    """Combines Objective 1 (success probability) with Objective 2 (funding benchmark)."""
    p = predict_funding(startup)
    info = {"Success Probability": f"{success_probability:.1%}",
            "XGBoost Benchmark": f"${p['xgb']:,.0f}", "ANN Benchmark": f"${p['ann']:,.0f}",
            "Best-Model Benchmark": f"${p['best']:,.0f}", "Funding Band": p["band"],
            "Typical range (within ~2x)": f"${p['best'] / 2:,.0f} - ${p['best'] * 2:,.0f}"}
    if success_probability < min_probability_hurdle:
        return {"Decision": "Pass (Below Viability Hurdle)", **info, "Minimum Hurdle": f"{min_probability_hurdle:.1%}",
                "Recommended Investment": "$0"}
    check = min(p["best"] * target_round_share * success_probability, investor_budget)
    return {"Decision": "Approved for Consideration", **info,
            "Target Round Participation": f"{target_round_share:.0%}",
            "Investor Check Budget": f"${investor_budget:,.0f}", "Recommended Investment Check": f"${check:,.0f}"}


print("\n" + "=" * 70 + "\nVENTURE CAPITAL SIZING RECOMMENDATION ENGINE (examples)\n" + "=" * 70)
demo_1 = {"primary_category": "Software", "market": "enterprise software", "country_code": "USA",
          "region_density": 5.0, "city_density": 5.0, "is_usa": 1, "founded_year": 2013,
          "first_funding_year": 2014, "first_funding_month": 3, "funding_lag_months": 8.0,
          "n_categories": 3, "funding_rounds": 2, "founded_missing": 0, "lag_missing": 0}
demo_2 = {"primary_category": "Games", "market": "games", "country_code": "ESP",
          "region_density": 2.0, "city_density": 2.0, "is_usa": 0, "founded_year": 2012,
          "first_funding_year": 2014, "first_funding_month": 11, "funding_lag_months": 24.0,
          "n_categories": 1, "funding_rounds": 1, "founded_missing": 0, "lag_missing": 0}
for title, startup, prob in [("CASE 1: High-potential enterprise software", demo_1, 0.72),
                             ("CASE 2: Low-probability candidate", demo_2, 0.21)]:
    print(f"\n--- {title} ---")
    for k, v in vc_investment_recommendation(startup, prob, investor_budget=1_500_000).items():
        print(f"  {k:<30}: {v}")

print("\nDONE. Objective 2 is finished.")
print("Notes for the report:")
print(" - Total funding is a hard target: the inputs describe WHAT a company is, not HOW FAR it got, so expect a")
print("   modest R2 (log) and ~45-55% within 3x. Present sizing as a funding BAND / range, not an exact figure.")
print(" - funding_rounds is a stage indicator. It is legitimate for 'size given the current stage' but it is partly a")
print("   result of the funding history, so say so explicitly (and report the WITHOUT numbers from Diagnostic A).")



###############################################################################
# SAVE ALL MODELS AND RESULTS  (add at the very end of the file)
###############################################################################

import os
import joblib

print("\nSaving Models and Results")

# ---- Folder (same one as before; created if it does not exist) ----
SAVE_DIR = MODELS_DIR
os.makedirs(SAVE_DIR, exist_ok=True)

# ---- 1. Objective 1 (Screening): the four best models ----
# Each one is a full pipeline (imputer + scaler + model), so it can be loaded and used directly.
joblib.dump(lr_best,  os.path.join(SAVE_DIR, 'logistic_regression_best.pkl'))
joblib.dump(svm_best, os.path.join(SAVE_DIR, 'svm_rbf_best.pkl'))
joblib.dump(xgb_best, os.path.join(SAVE_DIR, 'xgboost_best.pkl'))
joblib.dump(mlp_best, os.path.join(SAVE_DIR, 'mlp_best.pkl'))

# ---- 2. Objective 1: result tables ----
results_df.to_csv(os.path.join(SAVE_DIR, 'baseline_model_comparison.csv'), index=False)      # 4 models + 3 baselines
feature_importance.to_csv(os.path.join(SAVE_DIR, 'feature_importance_xgboost.csv'), index=False)
lr_coef.to_csv(os.path.join(SAVE_DIR, 'logistic_coefficients.csv'), index=False)
years_df.to_csv(os.path.join(SAVE_DIR, 'diagnostic_years_vs_no_years.csv'), index=False)
time_df.to_csv(os.path.join(SAVE_DIR, 'diagnostic_time_aware.csv'), index=False)
cv_summary_df.to_csv(os.path.join(SAVE_DIR, 'cv_stability.csv'), index=False)

# ---- 3. Objective 2 (Sizing): XGBoost, ANN and the preprocessing they need ----
joblib.dump(preprocessor, os.path.join(SAVE_DIR, 'sizing_preprocessor.pkl'))   # turns raw inputs into model inputs
joblib.dump(xgb_reg,      os.path.join(SAVE_DIR, 'sizing_xgboost.pkl'))
ann_reg.save(os.path.join(SAVE_DIR, 'sizing_ann.keras'))                       # neural networks use Keras format

# Numbers needed to use the ANN and the funding bands later
joblib.dump({'y_mean': y_mean, 'y_std': y_std,               # the ANN predicts a standardised value; this undoes it
             'best_model': best_model_name,                  # better Sizing model on the test set
             'band_edges': BAND_EDGES,                       # limits of the 5 funding bands
             'use_stage_feature': USE_STAGE_FEATURE},
            os.path.join(SAVE_DIR, 'sizing_meta.pkl'))

# ---- 4. Objective 2: result tables ----
results.to_csv(os.path.join(SAVE_DIR, 'sizing_model_comparison.csv'), index=False)
band_summary.to_csv(os.path.join(SAVE_DIR, 'sizing_error_by_band.csv'))

# ---- 5. Check: list what is now in the folder ----
print(f"\nSaved in {SAVE_DIR}:")
for file_name in sorted(os.listdir(SAVE_DIR)):  
    path = os.path.join(SAVE_DIR, file_name)
    if os.path.isfile(path):
        print(f"  {file_name:<45} {os.path.getsize(path) / 1024:>10,.1f} KB")
print("\nAll models and results saved.")


##############################################################################
# AUC Curve for all the models

import os
import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve

# Use the screening test labels directly from the processed directory to prevent overwrite
y_test_scr = pd.read_csv(os.path.join(PROCESSED_DIR, 'y_test.csv')).values.ravel()

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for i, name in enumerate(MODEL_NAMES):
  ax = axes[i]
  # test_scores contains the 1D predicted probabilities / decision scores
  fpr, tpr, _ = roc_curve(y_test_scr, test_scores[name])
  roc_auc = auc(fpr, tpr)

  ax.plot(
      fpr, tpr, color=colors[i], lw=2.5, label=f'{name} (AUC = {roc_auc:.3f})'
  )
  ax.plot(
      [0, 1],
      [0, 1],
      color='navy',
      lw=1.5,
      linestyle='--',
      label='Chance (AUC = 0.500)',
  )

  ax.set_xlim([0.0, 1.0])
  ax.set_ylim([0.0, 1.05])
  ax.set_xlabel(
      'False Positive Rate (1 - Specificity)', fontsize=10, fontweight='bold'
  )
  ax.set_ylabel('True Positive Rate (Recall)', fontsize=10, fontweight='bold')
  ax.set_title(f'Screening ROC: {name}', fontsize=12, fontweight='bold')
  ax.legend(loc='lower right', fontsize=10, frameon=True)
  ax.grid(True, alpha=0.3)

plt.suptitle(
    'Objective 1 (Screening): ROC Curves across 4 Models (Test Set)',
    fontsize=15,
    fontweight='bold',
    y=0.99,
)
plt.tight_layout()
plt.savefig(
    os.path.join(FIG_DIR, 'screening_roc_curves_2x2.png'),
    dpi=300,
    bbox_inches='tight',
)
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# Define binary benchmark on Sizing: 1 if funding >= median, 0 otherwise
median_cutoff = np.median(y_train)
y_test_bin = (y_test_actual >= median_cutoff).astype(int)

sizing_models = ['XGBoost', 'ANN']
sizing_colors = ['teal', 'coral']

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for ax, name, col in zip(axes, sizing_models, sizing_colors):
  # pred_log contains continuous predicted log funding which ranks deal size
  fpr, tpr, _ = roc_curve(y_test_bin, pred_log[name])
  roc_auc = auc(fpr, tpr)

  ax.plot(
      fpr, tpr, color=col, lw=2.5, label=f'{name} (AUC = {roc_auc:.3f})'
  )
  ax.plot(
      [0, 1],
      [0, 1],
      color='navy',
      lw=1.5,
      linestyle='--',
      label='Chance (AUC = 0.500)',
  )

  ax.set_xlim([0.0, 1.0])
  ax.set_ylim([0.0, 1.05])
  ax.set_xlabel(
      'False Positive Rate (1 - Specificity)', fontsize=10, fontweight='bold'
  )
  ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=10, fontweight='bold')
  ax.set_title(
      f'Sizing ROC (High Funding >= Median): {name}',
      fontsize=12,
      fontweight='bold',
  )
  ax.legend(loc='lower right', fontsize=10, frameon=True)
  ax.grid(True, alpha=0.3)

plt.suptitle(
    'Objective 2 (Sizing): ROC Curves for High-Funding Identification (Test Set)',
    fontsize=14,
    fontweight='bold',
    y=0.98,
)
plt.tight_layout()
plt.savefig(
    os.path.join(FIG_DIR, 'sizing_roc_curves_1x2.png'),
    dpi=300,
    bbox_inches='tight',
)
plt.show()

################################################################################

import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import auc, roc_curve

# Read the screening binary test labels directly to prevent variable overwrite
y_test_scr = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).values.ravel()

fig, ax = plt.subplots(figsize=(9, 7))

# Distinct colors and line styles to easily differentiate overlapping curves
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
linestyles = ["-", "--", "-.", ":"]

for i, name in enumerate(MODEL_NAMES):
  fpr, tpr, _ = roc_curve(y_test_scr, test_scores[name])
  roc_auc = auc(fpr, tpr)
  ax.plot(
      fpr,
      tpr,
      color=colors[i],
      linestyle=linestyles[i],
      lw=2.2,
      label=f"{name} (AUC = {roc_auc:.3f})",
  )

# Baseline chance diagonal
ax.plot(
    [0, 1],
    [0, 1],
    color="navy",
    lw=1.5,
    linestyle="--",
    alpha=0.7,
    label="Random Chance (AUC = 0.500)",
)

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel(
    "False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold"
)
ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
ax.set_title(
    "Objective 1 (Screening): ROC Curve Comparison (All 4 Models)",
    fontsize=13,
    fontweight="bold",
)
ax.legend(loc="lower right", fontsize=10, frameon=True)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(
    os.path.join(FIG_DIR, "screening_roc_combined.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.show()



import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

# Binary indicator: 1 if funding >= median, 0 otherwise
median_cutoff = np.median(y_train)
y_test_bin = (y_test_actual >= median_cutoff).astype(int)

fig, ax = plt.subplots(figsize=(9, 7))

sizing_models = ["XGBoost", "ANN"]
colors = ["teal", "coral"]
linestyles = ["-", "--"]

for name, col, ls in zip(sizing_models, colors, linestyles):
  fpr, tpr, _ = roc_curve(y_test_bin, pred_log[name])
  roc_auc = auc(fpr, tpr)
  ax.plot(
      fpr,
      tpr,
      color=col,
      linestyle=ls,
      lw=2.5,
      label=f"{name} (AUC = {roc_auc:.3f})",
  )

ax.plot(
    [0, 1],
    [0, 1],
    color="navy",
    lw=1.5,
    linestyle="--",
    alpha=0.7,
    label="Random Chance (AUC = 0.500)",
)

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel(
    "False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold"
)
ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
ax.set_title(
    "Objective 2 (Sizing): ROC Curve Comparison (High Funding >= Median)",
    fontsize=13,
    fontweight="bold",
)
ax.legend(loc="lower right", fontsize=10, frameon=True)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(
    os.path.join(FIG_DIR, "sizing_roc_combined.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.show()