
import pandas as pd
from pathlib import Path

# Locate the electricity dataset
file_path = Path("data/raw/LD2011_2014.txt")

# Check whether the file exists
if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found: {file_path}")

print("Loading electricity dataset...")

# Load the dataset
df = pd.read_csv(
    file_path,
    sep=";",
    decimal=",",
    index_col=0,
    parse_dates=True
)

print("\n===== DATASET INFORMATION =====")
print("Shape:", df.shape)

print("\n===== FIRST FIVE ROWS =====")
print(df.head())

print("\n===== DATA TYPES =====")
print(df.dtypes.head())

print("\n===== DATE RANGE =====")
print("Start:", df.index.min())
print("End:", df.index.max())

print("\n===== MISSING VALUES =====")
print("Total missing values:", df.isna().sum().sum())

print("\nDataset inspection completed!")
