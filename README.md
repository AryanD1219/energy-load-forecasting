# energy-load-forecasting
---
## Project Overview
This project focuses on forecasting electricity demand using historical energy generation data combined with aggregated weather features. A **linear regression baseline** is established and compared against a **nonlinear Support Vector Regression (SVR)** model to quantify performance improvements.

The goal is to evaluate whether nonlinear models provide meaningful gains over traditional linear approaches for energy load prediction.

---

## Data Description
### Energy Data (energy_dataset.csv)
- Hourly electricity load (Total Actual load) from Spain on Jan 1 2015
- Power generation by source (biomass, coal, nuclear, wind onshore/offshore)

### Weather Data (weather_features.csv)
- Hourly weather features across multiple cities in Spain on Jan 1 2015
- Features include:
  - Temperature
  - Pressure
  - Humidity
  - Wind speed
  - Rain (1h)
  - Cloud coverage
 For smooth processing, weather features are averaged with 3-hour rolling means and outliers are filtered by quantile clipping.

---

## Methodology

### 1. Data Preprocessing
- Timestamp alignment to UTC
- Merging energy and weather datasets on hourly timestamps
- Missing value removal and outlier clipping (1st-99th percentile)

### 2. Feature Selection
- A **Random Forest Regressor** is used to rank feature importance
- The **top 6 most important features** are selected for modeling

### 3. Models
- **Baseline Model:** Linear Regression  
- **Advanced Model:** Support Vector Regression (RBF kernel)

### 4. Evaluation Metrics
- **RMSE (Root Mean Squared Error)**
- **R² Score**

---



  
