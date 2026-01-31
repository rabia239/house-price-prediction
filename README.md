🏠 House Price Prediction with Machine Learning & Gradio

This project builds an end-to-end house price prediction system using multiple machine learning regression models and deploys the best-performing model via an interactive Gradio web interface.

The pipeline covers:

Data cleaning and validation

Feature engineering and outlier removal

Exploratory data analysis (EDA) and visualization

Model training, evaluation, and comparison

Real-time price prediction through a UI

📌 Features

Robust preprocessing with logical filtering for realistic housing data

Outlier removal using IQR method

Comparison of five regression models

Automatic feature scaling & one-hot encoding

Interactive Gradio interface for predictions

Clear visualizations for correlation, distributions, and model performance

📂 Dataset

File: House_Price.csv

Target variable: Price

Expected Columns
Column	Description
Area	House size in square feet
Bedrooms	Number of bedrooms
Bathrooms	Number of bathrooms
Floors	Number of floors
YearBuilt	Construction year
Location	Urban / Suburban / Rural / Downtown
Condition	Excellent / Good / Fair / Poor
Garage	0 = No, 1 = Yes
Price	House price (target)

🧹 Data Preprocessing

1. Cleaning

Duplicate removal

Missing values handled via:

Median for numeric features

Mode for categorical features

2. Logical Filtering

Ensures realistic housing data:

Bedrooms proportional to area

Floors ≤ bedrooms and area

Location-based price constraints

Year built & condition consistency

3. Feature Engineering

house_age = 2025 - YearBuilt

4. Outlier Removal

IQR-based filtering across all numeric columns

📊 Exploratory Data Analysis

Correlation heatmap (focused on features related to price)

Price distribution histogram

Boxplots showing price variation across top correlated features

🤖 Machine Learning Models

The following models are trained and evaluated:

Linear Regression

Random Forest Regressor

Gradient Boosting Regressor ⭐ (used for final prediction)

Support Vector Regressor

K-Nearest Neighbors Regressor

Evaluation Metrics

Mean Absolute Error (MAE)

Mean Squared Error (MSE)

Root Mean Squared Error (RMSE)

Bar plots are used to visually compare model performance.

🏆 Final Model

Gradient Boosting Regressor is selected for deployment due to superior performance across metrics.

🌐 Gradio Web Interface

Users can input house features and instantly receive a price prediction.

Input Parameters

Area (sqft)

Bedrooms

Bathrooms

Floors

Year Built

Location

Condition

Garage availability

The interface automatically:

Applies feature engineering

Encodes categorical variables

Scales features

Uses the trained model for prediction

🚀 How to Run
1. Install Dependencies
pip install pandas numpy matplotlib seaborn scikit-learn gradio

2. Run the Script
python main.py

3. Open the Gradio App

A local Gradio link will appear in the terminal. Open it in your browser to use the predictor.

📈 Example Output
Predicted Price: $425,360.78

🛠 Technologies Used

Python

Pandas, NumPy

Matplotlib, Seaborn

Scikit-learn

Gradio

📌 Future Improvements

Cross-validation & hyperparameter tuning

Model persistence with joblib

Feature importance visualization

Deployment to Hugging Face Spaces or cloud

👩‍💻 Author

Rabia Ekmekci, Deniz Karaca

Computer Engineering Student – Ankara University
