#!/usr/bin/env python3
"""
DLMDSPWP01 - "Programming with Python" course assignment.

For each of the training functions (y1..y4 in train.csv), find the ideal
function (out of the 50 candidates in ideal.csv) that fits it best in the
least-squares sense. Then, for every point in test.csv, decide whether it
"belongs" to one of the four chosen ideal functions: it belongs if the
absolute deviation from that ideal function does not exceed
sqrt(2) times the largest deviation observed while fitting the training
data to that ideal function.

Results are persisted to a SQLite database (train_table, ideal_table,
mapping_table, test_table) and visualised with Bokeh.

Usage:
    python main.py --data-dir /path/to/data [--db data.db] [--out plot.html]

The data directory is expected to contain:
    train.csv  (columns: x, y1, y2, y3, y4)
    ideal.csv  (columns: x, y1, y2, ..., y50)
    test.csv   (columns: x, y)

If a data directory is not supplied, the current directory is used. Missing
files produce a clear error message instead of a raw traceback.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sqlalchemy as sa


class DataFileError(Exception):
    """Raised when required input CSV files are missing or malformed."""


def _resolve_input_file(data_dir: Path, candidates: list[str]) -> Path:
    """Return the first existing file among candidates inside data_dir."""
    for name in candidates:
        path = data_dir / name
        if path.is_file():
            return path
    tried = ", ".join(candidates)
    raise DataFileError(
        f"Could not find any of [{tried}] inside data directory "
        f"'{data_dir}'. Make sure the CSV files are present there, or pass "
        f"--data-dir pointing to the folder that contains them."
    )


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, ideal and test CSVs from data_dir, with clear errors."""
    if not data_dir.is_dir():
        raise DataFileError(
            f"Data directory '{data_dir}' does not exist. Pass an existing "
            f"folder via --data-dir."
        )

    train_path = _resolve_input_file(data_dir, ["train.csv", "train1.csv"])
    ideal_path = _resolve_input_file(data_dir, ["ideal.csv", "ideal1.csv"])
    test_path = _resolve_input_file(data_dir, ["test.csv"])

    try:
        train = pd.read_csv(train_path)
        ideal = pd.read_csv(ideal_path)
        test = pd.read_csv(test_path)
    except pd.errors.ParserError as exc:
        raise DataFileError(f"Failed to parse one of the CSV files: {exc}") from exc

    for name, df, min_cols in (
        ("train", train, 2),
        ("ideal", ideal, 2),
        ("test", test, 2),
    ):
        if df.shape[1] < min_cols or "x" not in df.columns:
            raise DataFileError(
                f"'{name}' data at {data_dir} does not look like the expected "
                f"format (needs an 'x' column plus at least one y column). "
                f"Got columns: {list(df.columns)}"
            )

    return train, ideal, test


def fit_ideal_functions(train: pd.DataFrame, ideal: pd.DataFrame) -> pd.DataFrame:
    """For each training y-column, find the best-fitting ideal function.

    Returns a DataFrame indexed by training column name with columns:
    ideal_function, sse (sum of squared errors), max_deviation.
    """
    train_cols = [c for c in train.columns if c != "x"]
    ideal_cols = [c for c in ideal.columns if c != "x"]

    # Rename ideal columns so they can never collide with train column names
    # (both use y1, y2, ... by convention) when merged on x.
    ideal_renamed = ideal.rename(columns={c: f"__ideal__{c}" for c in ideal_cols})
    merged = pd.merge(train, ideal_renamed, on="x")

    rows = []
    for tcol in train_cols:
        best_col = None
        best_sse = None
        best_max_dev = None
        for icol in ideal_cols:
            diff = merged[tcol] - merged[f"__ideal__{icol}"]
            sse = float(np.sum(diff**2))
            max_dev = float(np.max(np.abs(diff)))
            if best_sse is None or sse < best_sse:
                best_sse = sse
                best_col = icol
                best_max_dev = max_dev
        rows.append(
            {
                "train_function": tcol,
                "ideal_function": best_col,
                "sse": best_sse,
                "max_deviation": best_max_dev,
            }
        )

    return pd.DataFrame(rows).set_index("train_function")


def classify_test_points(
    test: pd.DataFrame, ideal: pd.DataFrame, mapping: pd.DataFrame
) -> pd.DataFrame:
    """Classify each test point against the chosen ideal functions."""
    threshold_by_ideal = {
        row.ideal_function: row.max_deviation * np.sqrt(2)
        for row in mapping.itertuples()
    }

    ideal_indexed = ideal.set_index("x")

    results = []
    for _, trow in test.iterrows():
        x_val, y_val = trow["x"], trow["y"]
        best_func = None
        best_dev = None

        if x_val in ideal_indexed.index:
            ideal_row = ideal_indexed.loc[x_val]
            for ideal_col, threshold in threshold_by_ideal.items():
                y_ideal = ideal_row[ideal_col]
                dev = abs(y_val - y_ideal)
                if dev <= threshold and (best_dev is None or dev < best_dev):
                    best_dev = dev
                    best_func = ideal_col

        results.append(
            {
                "x": x_val,
                "y": y_val,
                "delta_y": best_dev,
                "ideal_function": best_func,
            }
        )

    return pd.DataFrame(results)


def persist_results(
    db_path: Path,
    train: pd.DataFrame,
    ideal: pd.DataFrame,
    mapping: pd.DataFrame,
    test_results: pd.DataFrame,
) -> None:
    engine = sa.create_engine(f"sqlite:///{db_path}")
    train.to_sql("train_table", engine, if_exists="replace", index=False)
    ideal.to_sql("ideal_table", engine, if_exists="replace", index=False)
    mapping.reset_index().to_sql("mapping_table", engine, if_exists="replace", index=False)
    test_results.to_sql("test_table", engine, if_exists="replace", index=False)
    engine.dispose()


def visualize(
    train: pd.DataFrame,
    ideal: pd.DataFrame,
    mapping: pd.DataFrame,
    test_results: pd.DataFrame,
    out_path: Path,
) -> None:
    from bokeh.io import output_file, save
    from bokeh.models import ColumnDataSource
    from bokeh.palettes import Category10
    from bokeh.plotting import figure

    output_file(str(out_path), title="DLMDSPWP01 results")

    p = figure(title="Training/test points and matched ideal functions",
               x_axis_label="x", y_axis_label="y", width=900, height=600)

    chosen_ideal_funcs = list(mapping["ideal_function"])
    palette = Category10[max(3, len(chosen_ideal_funcs))]

    for i, ideal_col in enumerate(chosen_ideal_funcs):
        p.line(ideal["x"], ideal[ideal_col], color=palette[i],
               legend_label=f"ideal {ideal_col}", line_width=2)

    matched = test_results[test_results["ideal_function"].notna()]
    unmatched = test_results[test_results["ideal_function"].isna()]

    for i, ideal_col in enumerate(chosen_ideal_funcs):
        subset = matched[matched["ideal_function"] == ideal_col]
        if len(subset):
            src = ColumnDataSource(subset)
            p.scatter("x", "y", source=src, color=palette[i], size=6,
                       marker="circle", legend_label=f"test -> {ideal_col}")

    if len(unmatched):
        src = ColumnDataSource(unmatched)
        p.scatter("x", "y", source=src, color="black", size=6,
                   marker="x", legend_label="unmatched")

    p.legend.click_policy = "hide"
    save(p)


def run(data_dir: Path, db_path: Path, out_path: Path) -> None:
    train, ideal, test = load_data(data_dir)

    print(f"Loaded train ({train.shape}), ideal ({ideal.shape}), "
          f"test ({test.shape}) from '{data_dir}'.")

    mapping = fit_ideal_functions(train, ideal)
    print("\nBest-fitting ideal functions:")
    print(mapping.to_string())

    test_results = classify_test_points(test, ideal, mapping)
    matched_count = test_results["ideal_function"].notna().sum()
    print(f"\n{matched_count}/{len(test_results)} test points matched an "
          f"ideal function.")

    persist_results(db_path, train, ideal, mapping, test_results)
    print(f"\nResults written to SQLite database '{db_path}'.")

    try:
        visualize(train, ideal, mapping, test_results, out_path)
        print(f"Visualization written to '{out_path}'.")
    except ImportError as exc:
        print(f"Skipping visualization: bokeh is not available ({exc}).",
              file=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("."),
        help="Directory containing train.csv, ideal.csv and test.csv "
             "(default: current directory).",
    )
    parser.add_argument(
        "--db", type=Path, default=None,
        help="Path of the SQLite database to write results to "
             "(default: <data-dir>/data.db).",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Path of the Bokeh HTML visualization to write "
             "(default: <data-dir>/results.html).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir
    db_path = args.db or (data_dir / "data.db")
    out_path = args.out or (data_dir / "results.html")

    try:
        run(data_dir, db_path, out_path)
    except DataFileError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - safety net for CLI use
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
