# Data Directory

This folder is where you should place your La Liga season CSV files.

## Data Format

Each CSV file should represent one season of match results with the following columns:

- `HomeTeam` - Name of the home team
- `AwayTeam` - Name of the away team
- `FTHG` - Full Time Home Goals (integer)
- `FTAG` - Full Time Away Goals (integer)

## Example Format
```csv
HomeTeam,AwayTeam,FTHG,FTAG
Barcelona,Real Madrid,2,1
Atletico Madrid,Sevilla,1,1
Valencia,Athletic Bilbao,3,0
```

## Data Sources

You can download La Liga historical data from:

- **Football-Data.co.uk**: https://www.football-data.co.uk/spainm.php
- **Kaggle**: Search for "La Liga" or "Spanish Football" datasets

## File Naming

While the application allows you to select any CSV files through the GUI, a recommended naming convention is:
```
season-1920.csv
season-2021.csv
season-2122.csv
season-2223.csv
```

## Minimum Requirements

- At least 2 season files are required for training
- More seasons generally improve prediction accuracy
- Files should be complete (all matches played)

## Note

CSV files are not included in this repository due to file size and licensing considerations. You must download them separately from the sources above.
```

5. **Save and close**

---

Your `data` folder should now look like:
```
data/
└── README.md          ← NEW