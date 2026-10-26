import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# Load Data
df = pd.read_csv('epcg23.csv')
# https://www.geeksforgeeks.org/pandas/ways-to-filter-pandas-dataframe-by-column-values/
# Keep employed only
df = df[df['LFSTAT'] == 1]
# Answered job-related questions
df = df[(df['OCEDRLP'] == '1')  | (df['OCEDRLP'] == '2') | (df['OCEDRLP'] == '3')]
# bachelor’s degree as their highest degree
df = df[df['DGRDG'] == 1]

# Outcomes function
def group_outcome(row):
    if row['OCEDRLP'] in ["1","2"]:
        return "In Field"
    elif row['OCEDRLP'] == "3" and row['NRREA'] == "6":
        return "Pushed Out"
    elif row['OCEDRLP'] == "3" and row['NRREA'] != "6":
        return "Opted Out"
    else:
        return "N/A"
df['outcome'] = df.apply(group_outcome, axis = 1)

# Impute BAYR values
# MICE Imputer
# https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html#sklearn.impute.IterativeImputer
imp = IterativeImputer(random_state=0)
# replace invalid columns with nan value
df['BAYR'] = df['BAYR'].replace(9999, np.nan)
# Use AGE column as a predictor to graduation year
cols = ['BAYR', 'AGE']
# Impute columns using MICE
imputed = imp.fit_transform(df[cols])
# Replace BAYR column with cleaned data
df['BAYR'] = imputed[:,0]
# Earned that degree between 2003 and 2021
df = df[(df['BAYR'] >= 2003) & (df['BAYR'] <= 2021)] 

# Change BAYR to years since earning degree
df["years_since_graduation"] = 2023 - df['BAYR']

columns = [
    "NBAMENG",   # Bachelor's major
    "NBANENG",   # Second major
    "BAYR",      # Graduation year
    "AGE",       # Age
    "BAPBP21C",  # Public/private college
    "BARGN",     # Degree earned in US or abroad
    "COMCOLI",   # Community college attendance
    "UGLOANR",   # Undergraduate loans
    "EDMOM",     # Mother's education
    "EDDAD",     # Father's education
    "CTZN",      # Citizenship status
    "years_since_graduation",
    "outcome",   # Target Variable
]

df_clean = df[columns].copy()

print(df_clean.head())
print(df_clean.shape)
print(df_clean.columns)

df_clean.to_csv("clean_data", index=False)
