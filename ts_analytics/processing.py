import polars as pl
from typing import Optional, Union
import polars.exceptions as pe
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns


class TimeSeriesData:
    """
    A class to load, hold, and perform quality checks on
    large time series datasets using Polars.
    """

    def __init__(
        self,
        df: pl.DataFrame,
        series_id_col: str = "SeriesID",
        date_col: str = "TRANS_DATE",
        target_col: str = "QTY",
        feature_cols: Optional[set[str]] = None,
        encoded_cols: Optional[set[str]] = None,
    ):
        self.df = df
        self.series_id_col = series_id_col
        self.date_col = date_col
        self.target_col = target_col
        self.encoded_cols = encoded_cols or set()

        # Initialize supported functions per instance
        self.supported_rolling_funcs = {
            "mean": "mean",
            "std": "std",
            "var": "var",
            "min": "min",
            "max": "max",
            "median": "median",
            "sum": "sum",
            "skew": "skew",
            "kurt": "kurt",
        }

    def _validate_columns(self):
        """Validate that required columns exist"""
        required_cols = {self.series_id_col, self.date_col, self.target_col}
        missing_cols = required_cols - set(self.df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    def __repr__(self):
        return (
            f"TimeSeriesData(shape={self.df.shape}, "
            f"series_col='{self.series_id_col}', "
            f"date_col='{self.date_col}', "
            f"target_col='{self.target_col}')"
        )

    def load_data(
        self,
        date_format: Optional[str] = None,
        sample: Optional[int] = None,  # <-- NEW PARAMETER
    ) -> "TimeSeriesData":
        """
        Loads data from a file (e.g., CSV, Parquet) into a Polars DataFrame.

        Args:
            file_path (Union[str, Path]): The path to the data file.
            date_format (Optional[str]): The format of the date string for parsing.
            sample (Optional[int]): If provided, loads a random sample of N
                                     unique series from the file. This is highly
                                     memory-efficient for testing on large datasets.
        """

        # .collect() executes the plan and materializes the final DataFrame
        print("Loading data into memory...")
        self.df = self.df.sort(self.series_id_col, self.date_col)
        print("Data loaded successfully.")

        feature_cols = set(self.df.columns) - set([self.date_col, self.target_col])

        # Auto-calculate feature_cols if not provided
        if feature_cols is None:
            self.feature_cols = set(self.df.columns) - {
                self.date_col,
                self.target_col,
                self.series_id_col,
            }
        else:
            self.feature_cols = feature_cols

        self._validate_columns()

        return

    # --- NEW METHOD FOR NULL VALUE CHECKING ---
    def check_null_values(self) -> pl.DataFrame:
        """
        Checks for null values in the entire DataFrame.

        Returns:
            pl.DataFrame: A DataFrame summarizing the null count and percentage
                        for each column, sorted by the most nulls.
        """
        null_report = self.df.null_count()

        # The fix is here: we specify the new column names directly in unpivot()
        # This is cleaner and avoids the .rename() step.
        null_report = null_report.unpivot(
            index=[],
            on=self.df.columns,
            variable_name="column_name",  # <-- The new column for the original names
            value_name="null_count",  # <-- The new column for the null counts
        )

        # Calculate percentage and sort
        total_rows = self.df.height
        if total_rows > 0:
            null_report = null_report.with_columns(
                (pl.col("null_count") / total_rows * 100)
                .round(2)
                .alias("null_percentage")
            )
        else:
            # Handle case of empty dataframe
            null_report = null_report.with_columns(
                pl.lit(0.0, dtype=pl.Float64).alias("null_percentage")
            )

        return null_report.sort("null_count", descending=True)

    # --- Methods from before (omitting for brevity) ---
    def get_total_series_count(self) -> int:  # ...
        return self.df[self.series_id_col].n_unique()

    def get_series_lengths(self) -> pl.DataFrame:  # ...
        return (
            self.df.group_by(self.series_id_col)
            .agg(pl.len().alias("num_transactions"))
            .sort("num_transactions", descending=True)
        )

    def check_consistent_frequency(
        self, expected_interval: str = "1d"
    ) -> Optional[pl.DataFrame]:  # ...

        # try:
        #     # FIX 1: Use the `expected_interval` parameter to create the duration
        #     expected_duration = pl.duration(expected_interval)
        # except pe.ComputeError:
        #     raise ValueError(
        #         f"The `expected_interval` string '{expected_interval}' is not a valid Polars duration."
        #     )

        # FIX 2: Ensure data is sorted before calculating diffs for correctness

        date_diffs = self.df.select(
            pl.col(self.series_id_col),
            pl.col(self.date_col).diff().over(self.series_id_col).alias("date_diff"),
        )

        inconsistent_series = date_diffs.filter(
            (pl.col("date_diff") != pl.duration(days=1))
            & (pl.col("date_diff").is_not_null())
        )

        if inconsistent_series.is_empty():
            return None

        # The output logic is already excellent
        return inconsistent_series.group_by(self.series_id_col).agg(
            pl.col("date_diff").unique().alias("gaps_found")
        )

    def plot_series_length_distribution(self, bins: int = 10):  # ...
        series_lengths = self.get_series_lengths()
        plt.figure(figsize=(6, 3))
        sns.histplot(data=series_lengths, x="num_transactions", bins=bins, kde=True)
        plt.title("Distribution of Series Lengths", fontsize=16)
        plt.xlabel("Number of Transactions (Series Length)", fontsize=12)
        plt.ylabel("Number of Series", fontsize=12)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.show()

    def run_quality_report(self):
        """
        Runs all quality checks and prints a summary report.
        """
        print("--- Data Quality Report ---")

        # 1. Total number of series
        total_series = self.get_total_series_count()
        print(f"\n✅ Total unique series found: {total_series}")

        # 2. Frequency consistency check
        print("\n✅ Checking for consistent daily frequency...")
        inconsistent_df = self.check_consistent_frequency()
        if inconsistent_df is None:
            print("  - OK: All series have a consistent daily frequency.")
        else:
            print(
                f"  - ❌ WARNING: Found {inconsistent_df.height} series with gaps or inconsistent frequency."
            )
            print("    Top 5 problematic series:")
            print(inconsistent_df.head(5))

        # 3. Null Value Check (run this first as it's fundamental)
        null_report = self.check_null_values()
        print("\n✅ Null Value Analysis:")
        # Only show columns that actually have nulls to keep the report clean
        problematic_nulls = null_report.filter(pl.col("null_count") > 0)
        if problematic_nulls.is_empty():
            print("  - OK: No null values found in any column.")
        else:
            print("  - ❌ WARNING: Null values found in the following columns:")
            print(problematic_nulls)

        # 4. Length of each series
        series_lengths = self.get_series_lengths()
        print(f"\n✅ Length (number of transactions) for top 5 series:")
        print(series_lengths.head(5))

        print("\n--- End of Report ---")

    def create_date_features(self) -> None:
        import holidays

        year_range = self.df.group_by(self.series_id_col).agg(
            pl.col(self.date_col).min().dt.year().alias("min_year"),
            pl.col(self.date_col).max().dt.year().alias("max_year"),
        )

        min_year = year_range.get_column("min_year")[0]
        max_year = year_range.get_column("max_year")[0]

        cyclical_expressions = [
            (2 * np.pi * pl.col("day") / 31).sin().cast(pl.Float32).alias("day_sin"),
            (2 * np.pi * pl.col("day") / 31).cos().cast(pl.Float32).alias("day_cos"),
            (2 * np.pi * pl.col("weekday") / 7)
            .sin()
            .cast(pl.Float32)
            .alias("weekday_sin"),
            (2 * np.pi * pl.col("weekday") / 7)
            .cos()
            .cast(pl.Float32)
            .alias("weekday_cos"),
        ]

        self.df = self.df.with_columns(
            # Add date part features from the TRANS_DATE column
            pl.col(self.date_col).dt.weekday().cast(pl.UInt8).alias("weekday"),
            pl.col(self.date_col).dt.day().cast(pl.UInt8).alias("day"),
            # # Add holiday feature. is_in() returns a boolean, so we cast it to an integer (0 or 1)
            # pl.col(self.date_col).is_in(th_holidays).cast(pl.UInt8).alias("th_holiday"),
            # pl.col(self.date_col).is_in(cn_holidays).cast(pl.UInt8).alias("cn_holiday"),
            # pl.col(self.date_col).is_in(us_holidays).cast(pl.UInt8).alias("us_holiday"),
        ).with_columns(cyclical_expressions)

        self.feature_cols = self.feature_cols | set(
            [
                "day",
                "weekday",
                "day_sin",
                "day_cos",
                "weekday_sin",
                "weekday_cos",
                # "th_holiday",
                # "cn_holiday",
                # "us_holiday",
            ]
        )

        return

    def create_numerical_features(self, feature_config: dict[str, list]):
        """
        Generates numerical time-series features based on a configuration dictionary.

        The config supports several feature types for each column:
        - "lag": [1, 2] -> Simple shifted values.
        - "diff": [1, 2] -> Difference from n periods ago.
        - "ma": [3, 7] -> Standard moving average over a window (includes current value).
        - "mean": [[1, 3]] -> Lagged rolling mean. A window of size 3, lagged by 1.
        - Other lagged functions (std, var, etc.) use the same [[lag, window_size]] notation.

        Args:
            feature_config (Dict[str, Any]): The configuration dictionary.

        Returns:
            pl.DataFrame: The DataFrame with the new feature columns.
        """
        if self.df is None:
            raise ValueError("DataFrame and sort_by_col must be set using load_data().")

        all_expressions = []

        for col_name, features in feature_config.items():
            for agg_func, params_list in features.items():
                if agg_func == "lag":
                    # --- Handle simple lag features ---
                    for lag_period in params_list:
                        alias = f"{col_name}_lag_{lag_period}"
                        expr = (
                            pl.col(col_name)
                            .shift(lag_period)
                            .over(self.series_id_col)
                            .alias(alias)
                        )
                        all_expressions.append(expr)
                        self.feature_cols = self.feature_cols | set([alias])

                # --- NEW: Handle standard difference features ---
                elif agg_func == "diff":
                    for period in params_list:
                        alias = f"{col_name}_diff_{period}"
                        expr = (
                            pl.col(col_name)
                            .diff(n=period)
                            .over(self.series_id_col)
                            .alias(alias)
                        )
                        all_expressions.append(expr)
                        self.feature_cols = self.feature_cols | set([alias])

                # --- NEW: Handle standard moving average features ---
                elif agg_func == "ma":
                    for window_size in params_list:
                        alias = f"{col_name}_ma_{window_size}"
                        expr = (
                            pl.col(col_name)
                            .rolling_mean(window_size=window_size)
                            .over(self.series_id_col)
                            .alias(alias)
                        )
                        all_expressions.append(expr)
                        self.feature_cols = self.feature_cols | set([alias])

                elif agg_func in self.supported_rolling_funcs:
                    # --- Handle LAGGED rolling window features ---
                    for params in params_list:
                        lag, window_size = params[0], params[1]
                        func_name = self.supported_rolling_funcs[agg_func]
                        alias = f"{col_name}_{func_name}_{lag}_{window_size}"

                        base_expr = pl.col(col_name).shift(lag)
                        rolling_method = getattr(base_expr, f"rolling_{func_name}")

                        expr = (
                            rolling_method(window_size=window_size)
                            .over(self.series_id_col)
                            .alias(alias)
                        )
                        all_expressions.append(expr)
                        self.feature_cols = self.feature_cols | set([alias])

                # elif agg_func == "sem":
                #     # --- Handle LAGGED Standard Error of the Mean (SEM) ---
                #     for params in params_list:
                #         lag, window_size = params[0], params[1]
                #         alias = f"{col_name}_sem_{lag}_{window_size}"
                #         std_dev = (
                #             pl.col(col_name)
                #             .shift(lag)
                #             .rolling_std(window_size=window_size)
                #         )
                #         expr = (std_dev / (window_size**0.5)).alias(alias)
                #         all_expressions.append(expr)
                else:
                    print(
                        f"Warning: Aggregation function '{agg_func}' is not supported. Skipping."
                    )

        # Ensure data is sorted before applying window functions
        # sorted_df = cls.df.sort(cls.sort_by_col)

        self.df = self.df.with_columns(all_expressions)

        return

    def split_train_test(
        self, train_end_date: datetime.date, test_start_date: datetime.date
    ) -> tuple[pl.DataFrame]:

        # --- 2. Create the training data using a filter ---
        # This selects all rows where TRANS_DATE is less than or equal to the end date.
        df_train = self.df.filter(pl.col(self.date_col) <= train_end_date)

        # --- 3. Create the testing data using a filter ---
        # This selects all rows where TRANS_DATE is greater than or equal to the start date.
        df_test = self.df.filter(
            pl.col(self.date_col) >= (test_start_date - timedelta(1))
        )

        # print("\nTest set BEFORE forward fill (notice the nulls):")
        # print(df_test)

        # --- 4. Perform a group-aware forward fill on the test set ---
        # We fill all columns EXCEPT the grouping and date columns.
        return (df_train, df_test)
