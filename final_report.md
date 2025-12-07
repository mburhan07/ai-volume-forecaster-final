# Quantitative AI Volume Forecasting System - Final Report

## Executive Summary
We developed a Quantitative AI forecasting system that generates 13-month numerical predictions using both statistical models and machine learning algorithms. The system combines 5 models using an ensemble approach and produces forecasts with 95% confidence intervals.

## Quantitative System Architecture

### Statistical Models (Week 7)
1. **Moving Average (MA-7)**
   - Mathematical Formula: ŷₜ = (1/n)∑xₜ₋ᵢ
   - Weight: 0.15
   - MAE: [your value]
   - R²: [your value]

2. **Exponential Smoothing (α = 0.3)**
   - Mathematical Formula: ŷₜ = αxₜ₋₁ + (1−α)ŷₜ₋₁
   - Weight: 0.15
   - RMSE: [your value]
   - Advantage: reduces the impact of older data using geometric decay.

### Machine Learning Models (Week 8)
3. **Linear Regression**
   - Model: y = β₀ + β₁x₁ + ... + βₙxₙ + ε
   - Weight: 0.20
   - Uses engineered numerical features (lags, rolling stats, calendar features).
   - R² Score: [your value]

4. **Random Forest**
   - 100 decision trees, average of trees is used as prediction.
   - Weight: 0.25
   - Captures nonlinear relationships and interactions.
   - Feature importance calculated using Gini impurity.

5. **XGBoost (Gradient Boosting)**
   - Loss function: L(y, ŷ) = ∑(y − ŷ)²
   - Weight: 0.25
   - Learning rate: 0.1
   - Regularization controls overfitting.

## Quantitative Analysis Results

### Statistical Pattern Discovery
- Trend: overall upward or downward movement is captured by time index.
- Seasonality: encoded using sine and cosine of day-of-year.
- Autocorrelation: lag features (1, 7, 30) capture repeated patterns.
- Residuals are monitored to see how much random noise remains.

### Mathematical Feature Engineering
Top quantitative features (example):
1. lag_1 (previous volume)
2. rolling_mean_7
3. day_sin (seasonal cycle)
4. month
5. rolling_std_30 (volatility)

## Numerical Forecast Results

### 13-Month Forecast (from program output)
- **Total Volume Forecast**: **452,390 units**
- **Average Monthly Volume**: **34,799 units**
- **Peak Month**: **July 2024**
- **Peak Volume**: **36,435 units**

Using the monthly forecast, we can also describe:
- The business should expect around 35k units per month on average.
- July is the busiest month and may need extra capacity.

### Confidence Intervals
- The system computes 95% confidence bands using the spread between the three ML models.
- Interpretation:
  - There is about a 95% chance that actual volume will fall between the lower and upper bounds.
  - 2.5% probability of being above the upper bound and 2.5% below the lower bound.

## Quantitative AI Concepts Applied

- **Chapter 18 – Statistical Learning**
  - Use of train/test splits, MAE/RMSE metrics, and ensemble methods.
- **Chapter 20 – Probabilistic Learning**
  - Confidence intervals and uncertainty estimates.
- **Ensemble Mathematics**
  - Final forecast: ŷ_ensemble = Σ(wᵢ × ŷᵢ) with Σwᵢ = 1.

## Model Performance (Example Table)
| Model                | MAE     | RMSE    | Weight |
|----------------------|---------|---------|--------|
| Moving Average       | [val]   | [val]   | 15%   |
| Exponential Smoothing| [val]   | [val]   | 15%   |
| Linear Regression    | [val]   | [val]   | 20%   |
| Random Forest        | [val]   | [val]   | 25%   |
| XGBoost              | [val]   | [val]   | 25%   |
| **Ensemble**         | **[val]** | **[val]** | **100%** |

(You can leave [val] placeholders or fill them later from Excel if you want.)

## Business Value

- Better planning for inventory and staffing across the next 13 months.
- Helps prevent stock-outs during the peak month (July 2024).
- Re
