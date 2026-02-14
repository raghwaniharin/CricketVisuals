import json
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import logging
from typing import List, Dict, Any
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cricket_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class CricketDataProcessor:
    """Processes cricket ball-by-ball data from JSON files."""

    def __init__(self, data_dir: Path, output_dir: Path):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        self.records = []
        self.error_files = []
        self.stats = {
            'total_files': 0,
            'processed_files': 0,
            'failed_files': 0,
            'total_balls': 0,
            'list_format': 0,
            'nested_format': 0
        }

    def safe_get_runs(self, ball: Dict) -> tuple:
        """
        Safely extract run values from the ball data.
        Handles both dict format (runs: {batter: X, extras: Y, total: Z})
        and simple format (runs: X, extras: Y)
        """
        runs_data = ball.get("runs", {})

        if isinstance(runs_data, dict):
            # Nested format: runs is a dictionary
            total_runs = runs_data.get("total", 0)
            batter_runs = runs_data.get("batter", 0)
            extras = runs_data.get("extras", 0)
        else:
            # Simple format: runs is a number
            total_runs = runs_data if runs_data is not None else 0
            batter_runs = total_runs
            extras = ball.get("extras", 0)

        return total_runs, batter_runs, extras

    def safe_get_extras_detail(self, ball: Dict) -> Dict[str, int]:
        """Extract detailed extras information."""
        extras_detail = ball.get("extras", {})
        if isinstance(extras_detail, dict):
            return {
                'wides': extras_detail.get('wides', 0),
                'noballs': extras_detail.get('noballs', 0),
                'byes': extras_detail.get('byes', 0),
                'legbyes': extras_detail.get('legbyes', 0),
                'penalty': extras_detail.get('penalty', 0)
            }
        return {
            'wides': 0,
            'noballs': 0,
            'byes': 0,
            'legbyes': 0,
            'penalty': 0
        }

    def safe_get_wicket_info(self, ball: Dict) -> tuple:
        """Extract wicket information."""
        wickets = ball.get("wickets", []) or ball.get("wicket")

        if not wickets:
            return False, None, None, None

        # Handle both list format and single dict format
        if isinstance(wickets, list) and len(wickets) > 0:
            wicket_info = wickets[0]
        elif isinstance(wickets, dict):
            wicket_info = wickets
        else:
            return False, None, None, None

        kind = wicket_info.get("kind")
        player_out = wicket_info.get("player_out")

        # Get fielder info
        fielders = wicket_info.get("fielders", [])
        fielder = fielders[0].get("name") if fielders and len(fielders) > 0 else None

        return True, kind, player_out, fielder

    def extract_ball_data(self, ball: Dict, match_id: Any, innings_no: int,
                          batting_team: str, over_no: int, ball_in_over: int) -> Dict:
        """Extract data from a single ball delivery."""

        # Get runs information
        total_runs, batter_runs, extras = self.safe_get_runs(ball)

        # Get extras detail
        extras_detail = self.safe_get_extras_detail(ball)

        # Get wicket information
        is_wicket, wicket_kind, player_out, fielder = self.safe_get_wicket_info(ball)

        # Handle both 'batter' and 'batsman' field names
        batsman = ball.get("batter") or ball.get("batsman")
        non_striker = ball.get("non_striker")

        return {
            "match_id": match_id,
            "innings": innings_no,
            "batting_team": batting_team,
            "over": over_no,
            "ball": ball_in_over,  # Use the passed ball number instead of looking in data
            "batsman": batsman,
            "non_striker": non_striker,
            "bowler": ball.get("bowler"),
            "runs_total": total_runs,
            "runs_batter": batter_runs,
            "runs_extras": extras,
            "extras_wides": extras_detail['wides'],
            "extras_noballs": extras_detail['noballs'],
            "extras_byes": extras_detail['byes'],
            "extras_legbyes": extras_detail['legbyes'],
            "extras_penalty": extras_detail['penalty'],
            "wicket": is_wicket,
            "wicket_kind": wicket_kind,
            "player_out": player_out,
            "fielder": fielder
        }

    def process_nested_structure(self, data: Dict, filename: str) -> int:
        """Process nested match structure format. Returns number of balls processed."""
        balls_in_file = 0

        # Try to get match_id from different possible locations
        match_id = (
                data.get("match_id") or
                data.get("info", {}).get("match_id") or
                filename.replace('.json', '')  # Use filename as fallback
        )

        if not match_id:
            logger.warning(f"Match ID not found in {filename}, using filename")
            match_id = filename.replace('.json', '')

        innings_list = data.get("innings", [])
        if not innings_list:
            logger.warning(f"No innings found in {filename}")
            return 0

        for innings_no, innings in enumerate(innings_list, start=1):
            batting_team = innings.get("team")

            overs_list = innings.get("overs", [])
            if not overs_list:
                continue

            for over in overs_list:
                over_no = over.get("over")
                if over_no is None:
                    continue

                # Handle both 'deliveries' and 'balls' field names
                balls = over.get("deliveries", []) or over.get("balls", [])

                if not balls:
                    continue

                # Process each ball, using list index as ball number
                for ball_idx, ball in enumerate(balls, start=1):
                    try:
                        record = self.extract_ball_data(
                            ball, match_id, innings_no, batting_team, over_no, ball_idx
                        )
                        self.records.append(record)
                        balls_in_file += 1
                    except Exception as e:
                        logger.error(f"Error processing ball in match {match_id}, "
                                     f"innings {innings_no}, over {over_no}, ball {ball_idx}: {e}")

        return balls_in_file

    def process_file(self, file_path: Path) -> bool:
        """Process a single JSON file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            balls_before = len(self.records)

            # CASE 1: File already contains a list of deliveries
            if isinstance(data, list):
                # List format - each item should already have match_id, innings, etc.
                self.records.extend(data)
                balls_added = len(data)
                self.stats['list_format'] += 1

            # CASE 2: Nested match structure (like your sample file)
            elif isinstance(data, dict):
                balls_added = self.process_nested_structure(data, file_path.name)
                if balls_added > 0:
                    self.stats['nested_format'] += 1

            else:
                logger.warning(f"Unknown data structure in {file_path.name}")
                return False

            self.stats['total_balls'] += balls_added

            if balls_added > 0:
                self.stats['processed_files'] += 1
                return True
            else:
                logger.warning(f"No balls extracted from {file_path.name}")
                return False

        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in {file_path.name}: {e}")
            self.error_files.append((file_path.name, str(e)))
            self.stats['failed_files'] += 1
            return False

        except Exception as e:
            logger.error(f"Error processing {file_path.name}: {e}")
            self.error_files.append((file_path.name, str(e)))
            self.stats['failed_files'] += 1
            return False

    def load_data(self) -> None:
        """Load all JSON files from data directory."""
        json_files = list(self.data_dir.glob("*.json"))
        self.stats['total_files'] = len(json_files)

        logger.info(f"Found {len(json_files)} JSON files")

        if len(json_files) == 0:
            logger.error(f"No JSON files found in {self.data_dir}")
            return

        for file in tqdm(json_files, desc="Reading JSON files"):
            self.process_file(file)

        logger.info(f"Processed {self.stats['processed_files']}/{self.stats['total_files']} files")
        logger.info(f"Failed files: {self.stats['failed_files']}")
        logger.info(f"List format files: {self.stats['list_format']}")
        logger.info(f"Nested format files: {self.stats['nested_format']}")
        logger.info(f"Total balls loaded: {self.stats['total_balls']}")

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize the dataframe."""
        logger.info("Starting data cleaning...")
        initial_rows = len(df)

        if initial_rows == 0:
            logger.error("DataFrame is empty - no data to clean")
            return df

        # Remove completely empty rows
        df = df.dropna(how="all")
        logger.info(f"Removed {initial_rows - len(df)} empty rows")

        # Fill missing numeric values
        numeric_cols = ['runs_total', 'runs_batter', 'runs_extras',
                        'extras_wides', 'extras_noballs', 'extras_byes',
                        'extras_legbyes', 'extras_penalty']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        # Handle wicket boolean
        if 'wicket' in df.columns:
            df["wicket"] = df["wicket"].fillna(False).astype(bool)

        # Standardize text columns
        text_columns = ["batsman", "bowler", "batting_team", "non_striker",
                        "wicket_kind", "player_out", "fielder"]
        for col in text_columns:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.strip()
                    .str.replace("nan", "")
                    .str.replace("None", "")
                    .replace("", None)
                )
                # Apply title case to player/team names
                if col in ["batsman", "bowler", "batting_team", "non_striker",
                           "player_out", "fielder"]:
                    df[col] = df[col].apply(lambda x: x.title() if pd.notna(x) else None)

        # Convert core identifier types
        df["match_id"] = df["match_id"].astype(str)  # Keep as string to handle various formats
        df["innings"] = pd.to_numeric(df["innings"], errors="coerce").astype(int)
        df["over"] = pd.to_numeric(df["over"], errors="coerce").astype(int)
        df["ball"] = pd.to_numeric(df["ball"], errors="coerce").astype(int)

        # Drop rows missing core identifiers
        before_drop = len(df)
        df = df.dropna(subset=["match_id", "innings", "over", "ball"])
        logger.info(f"Removed {before_drop - len(df)} rows with missing core identifiers")

        # Remove duplicate deliveries
        before_dedup = len(df)
        df = df.drop_duplicates(
            subset=["match_id", "innings", "over", "ball"],
            keep='first'
        )
        logger.info(f"Removed {before_dedup - len(df)} duplicate deliveries")

        # Sort chronologically
        df = df.sort_values(
            by=["match_id", "innings", "over", "ball"]
        ).reset_index(drop=True)

        # Add ball number within innings
        df["ball_number"] = df.groupby(["match_id", "innings"]).cumcount() + 1

        logger.info(f"Final dataset: {len(df)} rows")
        return df

    def validate_data(self, df: pd.DataFrame) -> None:
        """Validate the cleaned data and log any issues."""
        logger.info("Running data validation...")

        if len(df) == 0:
            logger.warning("Empty dataframe - skipping validation")
            return

        # Check for overs with unusual ball counts
        overs_check = (
            df.groupby(["match_id", "innings", "over"])
            .size()
            .reset_index(name="balls")
        )

        unusual_overs = overs_check[overs_check["balls"] > 6]
        if len(unusual_overs) > 0:
            logger.warning(f"Found {len(unusual_overs)} overs with more than 6 balls")
            logger.warning(f"Sample:\n{unusual_overs.head(10)}")

        # Check for missing critical data
        for col in ["batsman", "bowler", "batting_team"]:
            if col in df.columns:
                missing = df[col].isna().sum()
                if missing > 0:
                    logger.warning(f"Missing {col}: {missing} records ({missing / len(df) * 100:.2f}%)")

        # Check runs distribution
        if 'runs_total' in df.columns:
            logger.info(f"\nRuns distribution:\n{df['runs_total'].value_counts().sort_index().head(10)}")

        # Check wickets
        if 'wicket' in df.columns:
            total_wickets = df["wicket"].sum()
            logger.info(f"\nTotal wickets: {total_wickets}")

            if "wicket_kind" in df.columns and total_wickets > 0:
                logger.info(f"\nWicket types:\n{df[df['wicket']]['wicket_kind'].value_counts()}")

    def save_data(self, df: pd.DataFrame) -> None:
        """Save cleaned data and generate summary report."""
        # Save main CSV
        output_file = self.output_dir / "ball_by_ball_cleaned.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"✅ Cleaned data saved to: {output_file}")

        # Save error log if there were errors
        if self.error_files:
            error_file = self.output_dir / "error_files.csv"
            error_df = pd.DataFrame(self.error_files, columns=["filename", "error"])
            error_df.to_csv(error_file, index=False)
            logger.info(f"Error log saved to: {error_file}")

        # Generate summary report
        summary = {
            "processing_date": datetime.now().isoformat(),
            "files_processed": self.stats['processed_files'],
            "files_failed": self.stats['failed_files'],
            "total_files": self.stats['total_files'],
            "list_format_files": self.stats['list_format'],
            "nested_format_files": self.stats['nested_format'],
            "total_deliveries": len(df),
            "total_matches": int(df["match_id"].nunique()) if len(df) > 0 else 0,
            "total_runs": int(df["runs_total"].sum()) if len(df) > 0 else 0,
            "total_wickets": int(df["wicket"].sum()) if len(df) > 0 and 'wicket' in df.columns else 0
        }

        summary_file = self.output_dir / "processing_summary.json"
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Summary saved to: {summary_file}")

        # Print summary to console
        print("\n" + "=" * 60)
        print("PROCESSING SUMMARY")
        print("=" * 60)
        for key, value in summary.items():
            print(f"{key:.<40} {value}")
        print("=" * 60 + "\n")

    def process(self) -> pd.DataFrame:
        """Main processing pipeline."""
        logger.info("Starting cricket data processing...")

        # Load data
        self.load_data()

        if not self.records:
            logger.error("No records loaded. Check your data directory and file format.")
            print("\n⚠️  WARNING: No records were extracted from the JSON files!")
            print("This usually means:")
            print("  1. The JSON structure doesn't match what the script expects")
            print("  2. The 'innings' or 'overs' or 'deliveries' fields are missing")
            return pd.DataFrame()

        # Create DataFrame
        df = pd.DataFrame(self.records)
        logger.info(f"Created DataFrame with {len(df)} rows and {len(df.columns)} columns")
        logger.info(f"Columns: {list(df.columns)}")

        # Clean data
        df = self.clean_data(df)

        # Validate data
        self.validate_data(df)

        # Save data
        self.save_data(df)

        return df


def main():
    """Main execution function."""
    # Configuration
    DATA_DIR = Path(r"C:\Users\harin\Desktop\cric\raw")
    OUTPUT_DIR = Path(r"C:\Users\harin\Desktop\cric\processed")

    # Verify input directory exists
    if not DATA_DIR.exists():
        logger.error(f"Data directory not found: {DATA_DIR}")
        print(f"\n❌ ERROR: Directory not found: {DATA_DIR}")
        print("Please check the path and try again.")
        return None

    # Check if directory has JSON files
    json_count = len(list(DATA_DIR.glob("*.json")))
    if json_count == 0:
        logger.error(f"No JSON files found in: {DATA_DIR}")
        print(f"\n❌ ERROR: No .json files found in: {DATA_DIR}")
        return None

    print(f"\n✅ Found {json_count} JSON files in {DATA_DIR}")
    print("Starting processing...\n")

    # Process data
    processor = CricketDataProcessor(DATA_DIR, OUTPUT_DIR)
    df = processor.process()

    return df


if __name__ == "__main__":
    df = main()