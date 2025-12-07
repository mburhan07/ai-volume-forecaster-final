# ml_forecast.py
# Quantitative AI - Machine Learning Forecasting Module

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')


class MLForecaster:
    """Machine learning forecaster for numerical volume data"""

    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.models = {}
        self.test_predictions = {}
        self.metrics = {}
        self.forecast_df = None
        self.monthly_forecast = None

        # American flag banner
        print("\033[91m" + "=" * 60)  # Red
        print("\033[97m" + " 🤖QUANTITATIVE ML FORECASTER 🤖")  # White
        print("\033[94m" + "=" * 60 + "\033[0m")  # Blue

    def engineer_quantitative_features(self, window: int = 30) -> pd.DataFrame:
        """Create lag, rolling, time, and math features"""
        print("\n\033[96m📊ENGINEERING QUANTITATIVE FEATURES...\033[0m")

        df = self.data.copy()

        # Lag features (past values)
        for i in range(1, window + 1):
            df[f'lag_{i}'] = df['volume'].shift(i)

        # Rolling statistics
        df['rolling_mean_7'] = df['volume'].rolling(7).mean()
        df['rolling_mean_30'] = df['volume'].rolling(30).mean()
        df['rolling_std_7'] = df['volume'].rolling(7).std()
        df['rolling_std_30'] = df['volume'].rolling(30).std()
        df['rolling_min_7'] = df['volume'].rolling(7).min()
        df['rolling_max_7'] = df['volume'].rolling(7).max()

        # Math transforms
        df['log_volume'] = np.log1p(df['volume'])
        df['sqrt_volume'] = np.sqrt(df['volume'])
        df['volume_squared'] = df['volume'] ** 2

        # Calendar / time features
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        df['year'] = df.index.year
        df['day_sin'] = np.sin(2 * np.pi * df.index.dayofyear / 365)
        df['day_cos'] = np.cos(2 * np.pi * df.index.dayofyear / 365)

        # Binary flags
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_month_end'] = (df.index.day > 25).astype(int)

        # Simple time index
        df['time_index'] = range(len(df))

        # Drop rows with NaN (from lags & rolling)
        df = df.dropna()

        print(f"✓ Engineered {len(df.columns) - 1} quantitative features")
        print(f"✓ Feature dimensionality: {df.shape[1] - 1}")
        print(f"✓ Sample size: {len(df)} observations")

        return df

    def prepare_ml_features(self) -> pd.DataFrame:
        """Wrapper to create features"""
        return self.engineer_quantitative_features(window=30)

    def train_models(self, test_size: int = 90):
        """Train Linear Regression, Random Forest, XGBoost"""
        print("\n\033[93m🎓TRAINING ML MODELS...\033[0m")

        df = self.prepare_ml_features()

        feature_cols = [c for c in df.columns if c != 'volume']
        X = df[feature_cols]
        y = df['volume']

        train_size = len(X) - test_size
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        # 1. Linear Regression
        print("\n 📈Training Linear Regression...")
        linear = LinearRegression()
        linear.fit(X_train, y_train)
        linear_pred = linear.predict(X_test)
        linear_mae = mean_absolute_error(y_test, linear_pred)
        print(f" MAE: {linear_mae:.2f}")

        # 2. Random Forest
        print("\n 🌲Training Random Forest...")
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        rf_mae = mean_absolute_error(y_test, rf_pred)
        print(f" MAE: {rf_mae:.2f}")

        # 3. XGBoost
        print("\n 🚀Training XGBoost...")
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_mae = mean_absolute_error(y_test, xgb_pred)
        print(f" MAE: {xgb_mae:.2f}")

        self.models = {
            'linear': linear,
            'rf': rf,
            'xgb': xgb_model
        }

        self.test_predictions = {
            'actual': y_test,
            'linear': linear_pred,
            'rf': rf_pred,
            'xgb': xgb_pred
        }

        # Top features from Random Forest
        print("\n\033[92m📊TOP 5 IMPORTANT FEATURES:\033[0m")
        importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': self.models['rf'].feature_importances_
        }).sort_values('importance', ascending=False).head(5)

        for _, row in importance.iterrows():
            bar = '█' * int(row['importance'] * 100)
            print(f" {row['feature']}: {bar} {row['importance']:.3f}")

        return self.models

    def forecast_future(self, periods: int = 13 * 30) -> pd.DataFrame:
        """Forecast next 13 months (in days)"""
        print("\n\033[95m🔮GENERATING 13-MONTH FORECAST...\033[0m")

        if not self.models:
            raise ValueError("You must call train_models() before forecast_future().")

        df = self.prepare_ml_features()
        feature_cols = [c for c in df.columns if c != 'volume']

        forecasts = {
            'linear': [],
            'rf': [],
            'xgb': []
        }

        last_features = df[feature_cols].iloc[-1:].copy()

        for i in range(periods):
            future_date = df.index[-1] + pd.Timedelta(days=i + 1)

            # Update date-based columns
            last_features['day_of_week'] = future_date.dayofweek
            last_features['day_of_month'] = future_date.day
            last_features['month'] = future_date.month
            last_features['quarter'] = future_date.quarter
            last_features['is_weekend'] = int(future_date.dayofweek >= 5)
            last_features['is_month_end'] = int(future_date.day > 25)
            last_features['time_index'] = last_features['time_index'] + 1

            # Predictions from each model
            for name, model in self.models.items():
                pred = model.predict(last_features)[0]
                forecasts[name].append(pred)

            # Ensemble (simple average)
            ensemble_pred = np.mean([
                forecasts['linear'][-1],
                forecasts['rf'][-1],
                forecasts['xgb'][-1]
            ])

            # Update lag features: shift lag_1..lag_30
            for lag in range(30, 1, -1):
                col = f'lag_{lag}'
                prev = f'lag_{lag - 1}'
                if col in last_features.columns and prev in last_features.columns:
                    last_features[col] = last_features[prev].values
            if 'lag_1' in last_features.columns:
                last_features['lag_1'] = ensemble_pred

        future_dates = pd.date_range(
            start=df.index[-1] + pd.Timedelta(days=1),
            periods=periods,
            freq='D'
        )

        self.forecast_df = pd.DataFrame({
            'date': future_dates,
            'linear': forecasts['linear'],
            'rf': forecasts['rf'],
            'xgb': forecasts['xgb']
        })

        self.forecast_df['ensemble'] = self.forecast_df[['linear', 'rf', 'xgb']].mean(axis=1)

        # Confidence intervals based on spread of models
        std_models = self.forecast_df[['linear', 'rf', 'xgb']].std(axis=1)
        self.forecast_df['lower_bound'] = self.forecast_df['ensemble'] - 1.96 * std_models
        self.forecast_df['upper_bound'] = self.forecast_df['ensemble'] + 1.96 * std_models

        # Monthly aggregation for summary
        self.monthly_forecast = self.forecast_df.set_index('date').resample('M').agg({
            'ensemble': 'sum',
            'lower_bound': 'sum',
            'upper_bound': 'sum'
        })

        print(f"✓ Generated {periods} daily forecasts")
        print(f"✓ Aggregated to {len(self.monthly_forecast)} monthly forecasts")

        return self.forecast_df
