# Project 01: Exploratory Data Analysis of U.S. Fuel Economy Data

A beginner-friendly exploratory data analysis (EDA) of 40+ years of U.S. vehicle fuel-economy ratings from the EPA. This is **Project 1 of 15** in my Machine Learning portfolio. All 15 projects use the same dataset.

![Median fuel economy by model year](results/figures/fig3_mpg_by_year.png)

## 1. Project Overview

|                    |                                                                               |
| ------------------ | ----------------------------------------------------------------------------- |
| **Goal**     | Understand the dataset before building any Machine Learning model             |
| **Type**     | Exploratory Data Analysis (no model is trained)                               |
| **Dataset**  | EPA/DOE FuelEconomy.gov vehicle data, 50,744 rows x 84 columns                |
| **Tools**    | Python, pandas, NumPy, Matplotlib, seaborn, Jupyter Notebook                  |
| **Notebook** | [`notebooks/01_fuel_economy_eda.ipynb`](notebooks/01_fuel_economy_eda.ipynb) |

**Questions answered:**

1. What does the dataset contain?
2. Where are the missing values?
3. How has fuel economy changed over the years?
4. How does engine size affect fuel economy?
5. Which columns are strongly related to each other?

## 2. Dataset

- **Source:** U.S. Environmental Protection Agency (EPA) and U.S. Department of Energy (DOE), [FuelEconomy.gov](https://www.fueleconomy.gov/feg/download.shtml)
- **File:** `vehicles.csv.zip`, downloaded on 28 Nov 2026 (model years 1984-2027)
- **One row** = one vehicle configuration (year + make + model + engine + transmission)
- **License:** public domain (U.S. government data). This project is not endorsed by EPA or DOE.
- **Main column:** `comb08`, the combined city/highway fuel economy in miles per gallon (MPG)

The full dataset is **not** stored in this repository. Download it with `python src/download_data.py`. A small 500-row sample is included in `data/sample/`. See [`data/README.md`](data/README.md).

## 3. What is EDA, and why do it?

**Exploratory Data Analysis** means studying the data with tables and charts *before* building a model. It helps us:

- understand what each row and column means;
- find **missing or wrong values**;
- discover **patterns and relationships**;
- spot **data leakage**: columns that would let a model "cheat" by copying the answer.

A model trained on data we don't understand can give results that look good but are wrong.

## 4. Steps

1. **Load the data** with pandas (directly from the ZIP file).
2. **First look:** number of rows and columns, a few example rows.
3. **Select 14 useful columns** out of 84.
4. **Find missing values:** both empty cells (`NaN`) and the code `-1`, which means "not available".
5. **Simple cleaning:**
   - replace `-1` with `NaN`;
   - keep only normal gasoline vehicles, because electric cars use a different unit (MPGe);
   - group the 35 vehicle classes into 5 types.
6. **Summary statistics** with `describe()`.
7. **Six charts:** a bar chart, a histogram, a line chart, a scatter plot, a box plot and a heatmap.
8. **Key findings** and **conclusion**.

## 5. Results

### Missing values

![Missing values](results/figures/fig1_missing_values.png)

`co2` is missing in **62.9%** of rows. These gaps are hidden as the value `-1`, so `isna()` alone does not find them. The CO2 values are only given from model year 2013.

### Fuel economy distribution

![MPG distribution](results/figures/fig2_mpg_distribution.png)

Among 43,226 gasoline vehicles, the **median is 20 MPG**, and most vehicles are between 15 and 25 MPG.

### Fuel economy over time

| Model year | 1985 | 1995 | 2005 | 2010 | 2015 | 2020 | 2026 |
| ---------- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Median MPG | 19   | 18   | 19   | 20   | 22   | 22   | 21   |

Fuel economy stayed flat for about 25 years, improved between 2008 and 2017, and has dropped slightly since.

### Engine size vs fuel economy

![Engine size vs MPG](results/figures/fig4_engine_size_vs_mpg.png)

**Bigger engine = lower MPG** (correlation **-0.78**). The relationship is curved, not a straight line.

### Vehicle type

![MPG by vehicle type](results/figures/fig5_mpg_by_vehicle_type.png)

Median MPG: Car 21 · SUV 20 · Special purpose 17 · Pickup 16 · Van 15.

### Correlation

![Correlation heatmap](results/figures/fig6_correlation_heatmap.png)

`city08`, `highway08`, `comb08` and `fuelCost08` are very strongly related (|correlation| 0.82-0.99), because they all come from the same fuel-economy test.

## 6. Key Findings

1. The dataset has **50,744 vehicle configurations** and **84 columns** (model years 1984-2027).
2. Some missing values are **hidden as `-1`** (`co2`: 62.9%). An empty `atvType` means "normal vehicle", not missing.
3. Electric vehicles use **MPGe, not MPG**, so gasoline vehicles are analysed separately.
4. Median fuel economy went from **19 MPG (2008) to 23 MPG (2017)**, and is now about 21-22 MPG.
5. **Bigger engines mean lower MPG** (correlation -0.78).
6. **Data leakage warning:** when predicting `comb08` in later projects, we must not use `city08`, `highway08`, `fuelCost08` or `co2` as inputs.

## 7. Conclusion

The EPA dataset is large and useful, but it must be handled carefully: hidden missing values, mixed units and columns calculated from each other. These lessons are used in all the following projects.

**Limitation:** each row is a vehicle *configuration*, not a sale. The results describe which vehicles were offered, not how many were sold.

**Next:** Project 02, Data Cleaning and Feature Engineering.

## 8. How to Run

### Option A: VS Code (on your computer)

```bash
git clone https://github.com/ehsanaiverse/ml-project-01-fuel-economy-eda.git
cd ml-project-01-fuel-economy-eda
python -m venv .venv
.venv\Scripts\activate            # on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
```

Then open `notebooks/01_fuel_economy_eda.ipynb` in VS Code (with the Python and Jupyter extensions installed), select the `.venv` kernel, and click **Run All**.

### Option B: Google Colab

1. In Colab, choose **File -> Open notebook -> GitHub** and open `notebooks/01_fuel_economy_eda.ipynb` from this repository.
2. Insert a new code cell at the very top, paste the following, and run it:

```
!git clone https://github.com/ehsanaiverse/ml-project-01-fuel-economy-eda.git
%cd ml-project-01-fuel-economy-eda
!python src/download_data.py
%cd notebooks
```

3. Choose **Runtime -> Run all**. No GPU is needed.

**Quick test without downloading:** set `USE_SAMPLE = True` in Step 2 of the notebook to use the 500-row sample.

## Repository Structure

```
ml-project-01-fuel-economy-eda/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 01_fuel_economy_eda.ipynb
├── src/
│   └── download_data.py
├── data/
│   ├── README.md
│   ├── raw/                         # full dataset goes here (not uploaded to GitHub)
│   └── sample/
│       └── vehicles_sample_500.csv
└── results/
    └── figures/                     # the 6 charts
```

## Attribution

Data: U.S. EPA / U.S. DOE, FuelEconomy.gov (public domain).
Author: [Your Name], BS Artificial Intelligence, Machine Learning course project, 2026.
