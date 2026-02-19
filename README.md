# La Liga Table Predictor

A machine learning application that predicts La Liga football league standings based on historical team performance data using Random Forest classification.

## Overview

This application analyzes multiple seasons of match results to predict future league positions. It uses temporal cross-validation, where each season's statistics are used to predict the following season's final standings.

**Key Capabilities:**
- Random Forest classifier with automated preprocessing pipeline
- Statistical imputation for newly promoted teams without prior season data
- Dual interface: graphical user interface (GUI) and command-line interface (CLI)
- Probability-based position predictions using expected value calculations
- Export functionality for prediction results

## Quick Start

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Installation
```bash
# Install required packages
pip install -r requirements.txt
```

### Running the Application

**GUI Mode (default):**
```bash
python src/predictor.py
```

**Command-line Mode:**
```bash
python src/predictor.py --cli
```

## Data Format

Input CSV files should contain the following columns:

- `HomeTeam` - Home team name
- `AwayTeam` - Away team name  
- `FTHG` - Full-time home goals
- `FTAG` - Full-time away goals

Data sources:
- [Football-Data.co.uk](https://www.football-data.co.uk/)
- [Kaggle Football Datasets](https://www.kaggle.com/datasets)

## Usage

### GUI Mode

1. Launch the application
2. Click "Select Season Files" to choose CSV files containing match data
3. Click "Run Prediction" to generate predictions
4. View results in the output console
5. Optionally export results using "Save Results"

### CLI Mode

Edit the `base_path` variable in the code to point to your data directory:
```python
base_path = r"C:\LaLigadatafiles"
season_files = [
    os.path.join(base_path, "season-1920.csv"),
    os.path.join(base_path, "season-2021.csv"),
    # Add more seasons...
]
```

## Technical Details

### Machine Learning Pipeline
```
StandardScaler → Random Forest Classifier
```

**Model Configuration:**
- Algorithm: Random Forest
- Number of estimators: 100
- Maximum depth: 8
- Class weighting: Balanced (handles position imbalance)

### Features

The model uses seven statistical features per team:
- Total points
- Wins
- Draws
- Losses
- Goals scored (for)
- Goals conceded (against)
- Goal difference

### Prediction Methodology

Rather than hard classification, the model calculates expected positions using probability distributions:
```
Expected Position = Σ(P(position_i) × position_i)
```

This approach provides more nuanced predictions and captures uncertainty.

### Handling Promoted Teams

Teams without previous season data (newly promoted) receive imputed features based on the average statistics of the three lowest-performing teams from the prior season.

**Limitations of this approach:**
This is a pragmatic solution given the constraints of the dataset, but it has known limitations:
- Assumes promoted teams perform similarly to relegated teams (not always true)
- Doesn't account for second-division performance data
- Ignores transfer activity or managerial changes

**Potential improvements:**
- Incorporate second-division (La Liga 2) statistics when available
- Weight features based on historical promotion success rates
- Use league-average statistics instead of bottom-three average
- Implement a separate model specifically for newly promoted teams

This approach was chosen for its simplicity and reasonable baseline performance, with the understanding that more sophisticated imputation methods could improve predictions for promoted teams.

## Project Structure
```
la-liga-table-predictor/
├── src/
│   └── predictor.py          # Main application code
├── data/                     # Place CSV files here
├── examples/                 # Sample outputs and screenshots
├── requirements.txt          # Python dependencies
└── README.md                 # Documentation
```

## Example Output
```
PREDICTED LA LIGA TABLE FOR NEXT SEASON
==================================================
 1. Barcelona                (Expected: 1.24)
 2. Real Madrid              (Expected: 2.18)
 3. Atlético Madrid          (Expected: 3.45)
 4. Sevilla                  (Expected: 4.67)
...
```

## Model Performance Notes

- Predictions are probabilistic, not deterministic
- More historical seasons generally improve model accuracy
- Results reflect historical patterns and may not account for major transfers or coaching changes
- Performance varies by position (top/bottom positions often more predictable than mid-table)

## Future Improvements

Potential enhancements:
- Cross-validation with performance metrics
- Feature importance analysis and visualization
- Additional features (home/away form, head-to-head records)
- Support for multiple leagues
- Web-based interface
- Model comparison (XGBoost, Neural Networks)

## License

This project is available for educational and personal use.

## Contact

Questions or suggestions? Open an issue on GitHub. This was my first project so I am sure some improvements can be made!