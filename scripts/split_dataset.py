"""
Dataset Splitter - Splits a CSV dataset into Train and Test sets.
Supports chronological splitting for time-series and optional zip output.

Usage:
    # Chronological split on Time column:
    python split_dataset.py --input data.csv --test_size 0.2 --date_column Time --output_dir ./output

    # With zip output:
    python split_dataset.py --input data.csv --date_column Time --output_dir ./output --zip

    # Random split:
    python split_dataset.py --input data.csv --test_size 0.2 --output_dir ./output
"""

import argparse
import os
import zipfile
import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(
    input_path: str,
    test_size: float = 0.2,
    output_dir: str = ".",
    random_state: int = 42,
    stratify_column: str = None,
    date_column: str = None,
    zip_output: bool = False,
):
    # --- Load ---
    print(f"Loading dataset from: {input_path}")
    df = pd.read_csv(input_path, header=0)

    # Drop first column if it looks like a sequential row index (0, 1, 2, 3...)
    first_col = df.columns[0]
    if pd.api.types.is_numeric_dtype(df[first_col]):
        expected = pd.RangeIndex(len(df))
        if (df[first_col].reset_index(drop=True) == expected).all():
            print(f"  Dropping sequential index column: '{first_col}'")
            df = df.drop(columns=[first_col])

    # Drop any residual Unnamed columns
    df = df.drop(columns=[col for col in df.columns if col.startswith("Unnamed")], errors="ignore")
    df = df.reset_index(drop=True)

    print(f"  Total rows    : {len(df):,}")
    print(f"  Total columns : {len(df.columns)}")

    # --- Split ---
    if date_column:
        if date_column not in df.columns:
            raise ValueError(f"Date column '{date_column}' not found. Available: {list(df.columns)}")

        print(f"  Chronological split on: '{date_column}'")

        # Try common formats in order, fall back to mixed inference
        parsed = False
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                df[date_column] = pd.to_datetime(df[date_column], format=fmt)
                print(f"  Parsed '{date_column}' using format: {fmt}")
                parsed = True
                break
            except ValueError:
                continue

        if not parsed:
            print(f"  Warning: falling back to automatic date inference...")
            df[date_column] = pd.to_datetime(df[date_column], format="mixed", dayfirst=True)

        df = df.sort_values(date_column).reset_index(drop=True)

        split_idx = int(len(df) * (1 - test_size))
        train_df  = df.iloc[:split_idx].copy()
        test_df   = df.iloc[split_idx:].copy()

        print(f"  Train date range : {train_df[date_column].min()} → {train_df[date_column].max()}")
        print(f"  Test  date range : {test_df[date_column].min()}  → {test_df[date_column].max()}")

    else:
        stratify = df[stratify_column] if stratify_column else None
        if stratify_column:
            print(f"  Stratifying on: '{stratify_column}'")

        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )

    # --- Save CSVs ---
    os.makedirs(output_dir, exist_ok=True)

    base_name  = os.path.splitext(os.path.basename(input_path))[0]
    train_path = os.path.join(output_dir, f"{base_name}_train.csv")
    test_path  = os.path.join(output_dir, f"{base_name}_test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path,  index=False)

    # --- Zip (optional) ---
    train_zip_path = None
    test_zip_path  = None
    if zip_output:
        train_zip_path = os.path.join(output_dir, f"{base_name}_train.zip")
        test_zip_path  = os.path.join(output_dir, f"{base_name}_test.zip")

        with zipfile.ZipFile(train_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(train_path, arcname=os.path.basename(train_path))

        with zipfile.ZipFile(test_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(test_path, arcname=os.path.basename(test_path))

    # --- Summary ---
    print("\n Split complete!")
    print(f"  Train rows : {len(train_df):,}  ({100 * (1 - test_size):.0f}%)")
    print(f"  Test rows  : {len(test_df):,}  ({100 * test_size:.0f}%)")
    print(f"\n  Train file : {train_path}")
    print(f"  Test file  : {test_path}")
    if train_zip_path and test_zip_path:
        train_zip_kb = os.path.getsize(train_zip_path) / 1024
        test_zip_kb  = os.path.getsize(test_zip_path)  / 1024
        print(f"\n  Train zip  : {train_zip_path}  ({train_zip_kb:.1f} KB)")
        print(f"  Test zip   : {test_zip_path}  ({test_zip_kb:.1f} KB)")

    return train_df, test_df


def parse_args():
    parser = argparse.ArgumentParser(description="Split a CSV dataset into train/test sets.")
    parser.add_argument("--input",        required=True,           help="Path to the input CSV file.")
    parser.add_argument("--test_size",    type=float, default=0.2, help="Test set proportion (default: 0.2).")
    parser.add_argument("--output_dir",   default=".",             help="Output directory (default: current dir).")
    parser.add_argument("--random_state", type=int,   default=42,  help="Random seed for random split (default: 42).")
    parser.add_argument("--stratify",     default=None,            help="Column for stratified random splitting (optional).")
    parser.add_argument("--date_column",  default="Time",          help="Date/time column to sort on (default: Time).")
    parser.add_argument("--zip",          action="store_true",     help="Bundle each output CSV into its own zip archive.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset(
        input_path=args.input,
        test_size=args.test_size,
        output_dir=args.output_dir,
        random_state=args.random_state,
        stratify_column=args.stratify,
        date_column=args.date_column,
        zip_output=args.zip,
    )