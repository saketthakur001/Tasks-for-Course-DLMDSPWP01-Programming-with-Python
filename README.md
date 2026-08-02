# Tasks for Course DLMDSPWP01 - Programming with Python

Coursework for IU's DLMDSPWP01 ("Programming with Python") module: a small
data-analysis exercise that picks the best-fitting "ideal" functions for a
set of noisy training data, uses them to classify test points, and stores
everything in a SQLite database.

## What it does

1. Loads training data points (`train1.csv`) and 50 candidate "ideal"
   functions (`ideal1.csv`) into a SQLite database (`data.db`) via
   SQLAlchemy/pandas.
2. For each training data set, finds the ideal function with the lowest
   sum of squared deviations (least-squares fit) — selecting 4 ideal
   functions in total.
3. Loads `test.csv` and, for each test point, assigns it to one of the 4
   selected ideal functions if the deviation from that function does not
   exceed the largest training deviation for that function by more than a
   factor of `sqrt(2)`; records the deviation.
4. Saves the mapping results into a `test_table` in the database.
5. Visualizes the training points, chosen ideal functions, and test-point
   assignments with Bokeh.

## Key files

- `main.ipynb` — the actual, complete implementation described above
  (data loading → curve selection → test mapping → SQLite storage →
  Bokeh plot).
- `main.py` — an early/incomplete stub: it only loads a CSV into the
  database and stops there. It also references a file called `train.csv`,
  which doesn't exist in this repo (the real data file is `train1.csv`),
  so running it as-is will fail with a `FileNotFoundError`.
- `try error.ipynb` — a scratch notebook used while debugging the
  train/ideal loading and database-writing steps; not needed to run the
  project, kept as work-in-progress history.
- `train1.csv`, `ideal1.csv`, `test.csv` — the practice data points, the
  50 candidate ideal functions, and the test data points supplied for the
  assignment.
- `data.db` — SQLite database produced by running the notebook (checked
  into the repo from a previous run).

## Requirements

- Python 3
- `pandas`, `sqlalchemy`, `numpy`, `bokeh`

```bash
pip install pandas sqlalchemy numpy bokeh
```

## Usage

Run the full pipeline via the notebook:

```bash
jupyter notebook main.ipynb
```

Run cells top to bottom. It will (re)create `data.db` in the working
directory and open a Bokeh plot in the final cell.

`main.py` is not a working entry point in its current state (see
"Limitations" below) — use the notebook instead.

## Limitations

- `main.py` reads `train.csv`, a filename that isn't present in the repo
  (the data file is `train1.csv`), so it will crash if run directly.
- The project only uses one training/ideal data set (`train1.csv`,
  `ideal1.csv`); the notebook has commented-out placeholders for
  `train2.csv`–`train4.csv`, which were never provided.
- `try error.ipynb` is leftover debugging work, not a maintained part of
  the pipeline.
- No automated tests; this is coursework, not a production package.
