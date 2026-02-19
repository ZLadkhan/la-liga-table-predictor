import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from collections import defaultdict
from typing import Dict, List, Tuple
import io
import contextlib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class OutputCapture:
    """Capture stdout and stderr for display in GUI."""
    
    def __init__(self, text_widget):
        self.text_widget = text_widget
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        
    def write(self, text):
        self.text_widget.insert(tk.END, text)
        self.text_widget.see(tk.END)
        self.text_widget.update()
        
    def flush(self):
        pass


class LaLigaPredictor:
    """
    A machine learning model to predict La Liga table positions based on historical data.
    """
    
    def __init__(self, output_callback=None):
        self.model = None
        self.feature_columns = [
            "points", "wins", "draws", "losses", 
            "goals_for", "goals_against", "goal_diff"
        ]
        self.output_callback = output_callback or print
    
    def log(self, message):
        """Log message to output."""
        self.output_callback(message)
    
    def parse_match_results(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse raw match data into a standardized format.
        
        Args:
            df: Raw match data DataFrame
            
        Returns:
            Parsed DataFrame with standardized column names
        """
        df = df.copy()
        df["home_goals"] = df["FTHG"].astype(int)
        df["away_goals"] = df["FTAG"].astype(int)
        df.rename(columns={"HomeTeam": "Team 1", "AwayTeam": "Team 2"}, inplace=True)
        return df

    def calculate_season_summary(self, matches: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate team statistics for a complete season.
        
        Args:
            matches: DataFrame containing match results
            
        Returns:
            DataFrame with team statistics and league positions
        """
        # Initialize team statistics
        teams: Dict[str, Dict[str, int]] = defaultdict(lambda: {
            "points": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "goals_for": 0,
            "goals_against": 0,
        })
        
        # Process each match
        for _, row in matches.iterrows():
            home_team, away_team = row["Team 1"], row["Team 2"]
            home_goals, away_goals = row["home_goals"], row["away_goals"]
            
            # Update goal statistics
            teams[home_team]["goals_for"] += home_goals
            teams[home_team]["goals_against"] += away_goals
            teams[away_team]["goals_for"] += away_goals
            teams[away_team]["goals_against"] += home_goals
            
            # Determine match outcome and update points/results
            if home_goals > away_goals:  # Home win
                teams[home_team]["points"] += 3
                teams[home_team]["wins"] += 1
                teams[away_team]["losses"] += 1
            elif home_goals < away_goals:  # Away win
                teams[away_team]["points"] += 3
                teams[away_team]["wins"] += 1
                teams[home_team]["losses"] += 1
            else:  # Draw
                teams[home_team]["points"] += 1
                teams[away_team]["points"] += 1
                teams[home_team]["draws"] += 1
                teams[away_team]["draws"] += 1
        
        # Convert to DataFrame and calculate additional metrics
        data = []
        for team, stats in teams.items():
            goal_diff = stats["goals_for"] - stats["goals_against"]
            data.append({**stats, "team": team, "goal_diff": goal_diff})
        
        # Create summary DataFrame and sort by league position criteria
        summary = pd.DataFrame(data)
        summary = summary.sort_values(
            ["points", "goal_diff", "goals_for"], 
            ascending=[False, False, False]
        ).reset_index(drop=True)
        
        summary["position"] = summary.index + 1
        return summary

    def prepare_training_data(self, season_files: List[str]) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Prepare training data from multiple seasons.
        
        Args:
            season_files: List of file paths to season data
            
        Returns:
            Tuple of (training features, training targets, latest season features)
        """
        self.log("📊 Processing season files...")
        
        # Process all season files
        season_summaries: Dict[str, pd.DataFrame] = {}
        for i, file_path in enumerate(season_files):
            self.log(f"   • Loading season {i+1}/{len(season_files)}: {os.path.basename(file_path)}")
            raw_data = pd.read_csv(file_path)
            parsed_matches = self.parse_match_results(raw_data)
            season_summary = self.calculate_season_summary(parsed_matches)
            season_summaries[file_path] = season_summary

        self.log("🔄 Building training dataset from consecutive seasons...")
        
        # Build training data from consecutive seasons
        feature_rows, target_rows = [], []
        
        for i in range(len(season_files) - 1):
            prev_season = season_summaries[season_files[i]].set_index("team")
            curr_season = season_summaries[season_files[i + 1]].set_index("team")

            # Calculate default features for new teams (average of bottom 3 from previous season)
            bottom_three = prev_season.sort_values(
                ["points", "goal_diff", "goals_for"], 
                ascending=[True, True, True]
            ).head(3)
            default_features = bottom_three[self.feature_columns].mean().to_dict()

            # Create training examples
            for team, current_stats in curr_season.iterrows():
                if team in prev_season.index:
                    # Use actual previous season stats
                    team_features = prev_season.loc[team][self.feature_columns].to_dict()
                else:
                    # Use default features for promoted teams
                    team_features = default_features.copy()
                
                feature_rows.append(team_features)
                target_rows.append(current_stats["position"])

        X_train = pd.DataFrame(feature_rows)
        y_train = pd.Series(target_rows)

        # Prepare features for prediction (latest season)
        latest_season = season_summaries[season_files[-1]].set_index("team")
        latest_features_df = latest_season[self.feature_columns].copy()

        self.log(f"✅ Training data prepared: {len(X_train)} samples, {len(X_train.columns)} features")
        return X_train, y_train, latest_features_df

    def build_and_train_model(self, X: pd.DataFrame, y: pd.Series) -> Pipeline:
        """
        Build and train the machine learning pipeline.
        
        Args:
            X: Training features
            y: Training targets
            
        Returns:
            Trained Pipeline model
        """
        self.log("🤖 Building and training Random Forest model...")
        
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                random_state=42,
                class_weight="balanced"
            ))
        ])
        
        self.model.fit(X, y)
        self.log("✅ Model training completed successfully!")
        return self.model

    def predict_league_table(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Predict league table positions for teams.
        
        Args:
            features: Team features DataFrame
            
        Returns:
            DataFrame with predicted positions and expected positions
        """
        if self.model is None:
            raise ValueError("Model must be trained before making predictions")
        
        self.log("🔮 Generating predictions...")
        
        # Get prediction probabilities and calculate expected positions
        probabilities = self.model.predict_proba(features)
        position_classes = self.model.named_steps["classifier"].classes_
        expected_positions = probabilities.dot(position_classes)
        
        # Create prediction DataFrame
        predictions = pd.DataFrame({
            "team": features.index,
            "expected_position": expected_positions
        })
        
        # Sort by expected position and assign predicted ranks
        predictions = predictions.sort_values("expected_position").reset_index(drop=True)
        predictions["predicted_rank"] = predictions.index + 1
        
        return predictions[["predicted_rank", "team", "expected_position"]]

    def run_prediction(self, season_files: List[str]) -> pd.DataFrame:
        """
        Complete pipeline: prepare data, train model, and make predictions.
        
        Args:
            season_files: List of file paths to season data
            
        Returns:
            DataFrame with predicted league table
        """
        self.log("🚀 Starting La Liga Table Prediction")
        self.log("=" * 50)
        
        X_train, y_train, latest_features = self.prepare_training_data(season_files)
        self.build_and_train_model(X_train, y_train)
        predictions = self.predict_league_table(latest_features)
        
        self.log("\n🏆 PREDICTED LA LIGA TABLE FOR NEXT SEASON")
        self.log("=" * 50)
        
        for _, row in predictions.iterrows():
            rank = int(row['predicted_rank'])
            team = row['team']
            expected_pos = row['expected_position']
            self.log(f"{rank:2d}. {team:<25} (Expected: {expected_pos:.2f})")
        
        self.log("\n✅ Prediction completed successfully!")
        return predictions


class LaLigaPredictorGUI:
    """GUI application for La Liga predictions."""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("La Liga Table Predictor")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        # Style configuration
        style = ttk.Style()
        style.theme_use('clam')
        
        self.season_files = []
        self.predictor = None
        self.setup_ui()
        
    def setup_ui(self):
        """Setup the user interface."""
        # Header
        header_frame = ttk.Frame(self.root)
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        
        title_label = ttk.Label(
            header_frame, 
            text="⚽ La Liga Table Predictor", 
            font=('Arial', 16, 'bold')
        )
        title_label.pack()
        
        subtitle_label = ttk.Label(
            header_frame, 
            text="Machine Learning Prediction System", 
            font=('Arial', 10)
        )
        subtitle_label.pack()
        
        # File selection frame
        file_frame = ttk.LabelFrame(self.root, text="📁 Data Files", padding=10)
        file_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Button(
            file_frame, 
            text="Select Season Files", 
            command=self.select_files
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.files_label = ttk.Label(file_frame, text="No files selected")
        self.files_label.pack(side=tk.LEFT)
        
        # Control buttons
        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.predict_button = ttk.Button(
            button_frame, 
            text="🚀 Run Prediction", 
            command=self.run_prediction_threaded,
            state=tk.DISABLED
        )
        self.predict_button.pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(
            button_frame, 
            text="📋 Clear Output", 
            command=self.clear_output
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(
            button_frame, 
            text="💾 Save Results", 
            command=self.save_results
        ).pack(side=tk.LEFT)
        
        # Progress bar
        self.progress = ttk.Progressbar(
            self.root, 
            mode='indeterminate'
        )
        self.progress.pack(fill=tk.X, padx=10, pady=5)
        
        # Output display
        output_frame = ttk.LabelFrame(self.root, text="📊 Output", padding=5)
        output_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.output_text = scrolledtext.ScrolledText(
            output_frame, 
            wrap=tk.WORD, 
            font=('Courier New', 10),
            bg='black',
            fg='green'
        )
        self.output_text.pack(fill=tk.BOTH, expand=True)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            self.root, 
            textvariable=self.status_var, 
            relief=tk.SUNKEN, 
            anchor=tk.W
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        
        # Initialize with welcome message
        self.write_output("🎯 Welcome to La Liga Table Predictor!\n")
        self.write_output("📝 Instructions:\n")
        self.write_output("   1. Click 'Select Season Files' to choose your CSV data files\n")
        self.write_output("   2. Click 'Run Prediction' to start the analysis\n")
        self.write_output("   3. View results in this output window\n\n")
        self.write_output("Ready to predict the future of La Liga! ⚽\n")
        self.write_output("-" * 50 + "\n")
    
    def write_output(self, text):
        """Write text to output window."""
        self.output_text.insert(tk.END, text)
        self.output_text.see(tk.END)
        self.output_text.update()
    
    def select_files(self):
        """Open file dialog to select season files."""
        files = filedialog.askopenfilenames(
            title="Select La Liga Season Files",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=os.getcwd()
        )
        
        if files:
            self.season_files = sorted(list(files))
            self.files_label.config(text=f"{len(self.season_files)} files selected")
            self.predict_button.config(state=tk.NORMAL)
            self.status_var.set(f"Selected {len(self.season_files)} season files")
            
            self.write_output(f"\n📁 Selected {len(self.season_files)} season files:\n")
            for i, file in enumerate(self.season_files, 1):
                self.write_output(f"   {i}. {os.path.basename(file)}\n")
            self.write_output("\n")
    
    def run_prediction_threaded(self):
        """Run prediction in a separate thread to avoid freezing GUI."""
        if not self.season_files:
            messagebox.showerror("Error", "Please select season files first!")
            return
        
        # Start progress bar and disable button
        self.progress.start(10)
        self.predict_button.config(state=tk.DISABLED)
        self.status_var.set("Running prediction...")
        
        # Run prediction in separate thread
        thread = threading.Thread(target=self.run_prediction)
        thread.daemon = True
        thread.start()
    
    def run_prediction(self):
        """Run the actual prediction."""
        try:
            self.predictor = LaLigaPredictor(output_callback=self.write_output)
            predictions = self.predictor.run_prediction(self.season_files)
            
            # Store results for saving
            self.last_predictions = predictions
            
        except FileNotFoundError as e:
            self.write_output(f"❌ Error: Could not find data files.\n")
            self.write_output(f"Details: {str(e)}\n")
            messagebox.showerror("File Error", f"Could not find data files:\n{str(e)}")
        except Exception as e:
            self.write_output(f"❌ An error occurred: {str(e)}\n")
            messagebox.showerror("Error", f"An error occurred:\n{str(e)}")
        finally:
            # Stop progress bar and re-enable button
            self.progress.stop()
            self.predict_button.config(state=tk.NORMAL)
            self.status_var.set("Prediction completed")
    
    def clear_output(self):
        """Clear the output window."""
        self.output_text.delete(1.0, tk.END)
        self.status_var.set("Output cleared")
    
    def save_results(self):
        """Save prediction results to a file."""
        if not hasattr(self, 'last_predictions'):
            messagebox.showwarning("No Results", "No prediction results to save!")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save Prediction Results",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                if file_path.endswith('.csv'):
                    self.last_predictions.to_csv(file_path, index=False)
                else:
                    with open(file_path, 'w') as f:
                        f.write("La Liga Table Prediction Results\n")
                        f.write("=" * 40 + "\n\n")
                        for _, row in self.last_predictions.iterrows():
                            f.write(f"{int(row['predicted_rank'])}. {row['team']} (Expected: {row['expected_position']:.2f})\n")
                
                self.write_output(f"💾 Results saved to: {file_path}\n")
                self.status_var.set(f"Results saved to {os.path.basename(file_path)}")
                messagebox.showinfo("Success", f"Results saved successfully to:\n{file_path}")
            except Exception as e:
                self.write_output(f"❌ Error saving file: {str(e)}\n")
                messagebox.showerror("Save Error", f"Could not save file:\n{str(e)}")
    
    def run(self):
        """Start the GUI application."""
        self.root.mainloop()


def main():
    """Main execution function."""
    # Check if GUI should be used
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        # Run command line version
        base_path = r"C:\LaLigadatafiles"
        season_files = [
            os.path.join(base_path, "season-1920.csv"),
            os.path.join(base_path, "season-2021.csv"),
            os.path.join(base_path, "season-2122.csv"),
            os.path.join(base_path, "season-2223.csv"),
            os.path.join(base_path, "season-2324.csv"),
            os.path.join(base_path, "season-2425.csv"),
        ]
        
        predictor = LaLigaPredictor()
        
        try:
            predictions = predictor.run_prediction(season_files)
        except FileNotFoundError as e:
            print(f"Error: Could not find data files. Please check the file paths.")
            print(f"Looking for files in: {base_path}")
        except Exception as e:
            print(f"An error occurred: {str(e)}")
    else:
        # Run GUI version
        app = LaLigaPredictorGUI()
        app.run()


if __name__ == "__main__":
    main()