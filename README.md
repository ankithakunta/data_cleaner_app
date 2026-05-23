# DataForge — Data Cleaning & Reporting Automation Suite

A full-stack UI-based tool for automated data cleaning, analysis, and report generation using Python, Flask, Pandas, Matplotlib, and Seaborn.

---

## Features

### Data Ingestion
- Upload CSV, Excel (.xlsx, .xls) files
- Built-in sample dataset generator (with missing values, duplicates, outliers)

### Automated Analysis
- Missing value detection and percentage breakdown
- Duplicate row detection
- Data type profiling
- Numeric statistics (mean, median, std, min, max)
- Outlier detection using IQR method

### Cleaning Operations
- Remove duplicate rows
- Fill missing values: mean / median / mode / custom value
- Drop rows with missing values (per column or all)
- Drop columns
- Rename columns
- Strip whitespace from text columns
- Uppercase / Lowercase text
- Type conversion (float, int, string, boolean)
- Remove outliers using IQR method
- Z-score standardization
- Min-max normalization (0–1 scaling)

### Visual Reporting (Auto-Generated Charts)
- Missing values bar chart
- Data type distribution donut chart
- Numeric column distribution histograms
- Correlation heatmap
- Outlier boxplots

### Export
- Download cleaned data as CSV, Excel, or JSON
- Full operations audit log

---

## Setup & Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
python app.py
```

### 3. Open in Browser
```
http://localhost:5000
```

---

## Project Structure

```
data_cleaner_app/
├── app.py              # Flask backend — all logic
├── requirements.txt    # Python dependencies
├── README.md
├── templates/
│   └── index.html      # Full UI (single-page app)
├── uploads/            # Temp file storage
├── reports/            # Report output folder
└── static/
    ├── css/
    └── js/
```

---

## Tech Stack

| Layer       | Technology              |
|-------------|-------------------------|
| Backend     | Python 3.10+, Flask     |
| Data        | Pandas, NumPy           |
| Charts      | Matplotlib, Seaborn     |
| Frontend    | HTML5, CSS3, Vanilla JS |
| Export      | openpyxl, pandas        |

---

## Usage Guide

1. **Upload** your CSV or Excel file (or download the sample)
2. **Review** the Dataset Overview panel — rows, columns, missing values, duplicates
3. **Queue operations** from the Cleaning Operations panel
4. Click **⚡ Apply All Operations** to execute
5. Switch to the **Charts** tab to view visual reports
6. Visit the **Report** tab for a quality summary
7. **Export** your cleaned data in your preferred format

---

## Educational Concepts Covered

- Data preprocessing pipeline design
- Handling missing data strategies
- Outlier detection with IQR
- Feature scaling and normalization
- Automated reporting and visualization
- REST API design with Flask
- Session-based stateful data processing
