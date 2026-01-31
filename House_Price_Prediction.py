import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('House_Price.csv')  

# Overview
print("Dataset shape:", df.shape)
print(df.info())
print(df.describe())

# Remove duplicates
df = df.drop_duplicates()

# Handle missing values
numeric_cols = df.select_dtypes(include=['number']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Logical filtering for realistic values
df = df[
    (df['Bedrooms'] <= df['Area'] / 300) &  # ~300 sqft per bedroom
    (df['Bathrooms'] <= df['Bedrooms']) &
    (df['Floors'] <= df['Bedrooms']) &
    (df['Floors'] <= df['Area'] / 1000) &  # ~1000 sqft per floor
    (df['Price'] / df['Area'] >= 80)  # price per sqft at least 80
]

# Location-based Price Filtering
df = df[~((df['Location'].isin(['Downtown', 'Urban'])) & (df['Price'] < 200000))]  # setting a lowerbound to price for houses in good locations
df = df[~((df['Location'].isin(['Rural', 'Suburban'])) & (df['Price'] > 800000))]  # setting a upperbound to price for houses in bad locations

# Year Built & Condition Filtering
df = df[~((df['YearBuilt'] >= 2010) & (df['Condition'].isin(['Excellent', 'Good'])) & (df['Price'] < 300000))]
df = df[~((df['YearBuilt'] < 1970) & (df['Condition'] == 'Poor') & (df['Price'] > 300000))]



# Feature Engineering
if 'year built' in df.columns:
    df['house_age'] = 2025 - df['year built']

# Outlier Removal using IQR
Q1 = df[numeric_cols].quantile(0.25)
Q3 = df[numeric_cols].quantile(0.75)
IQR = Q3 - Q1
df = df[~((df[numeric_cols] < (Q1 - 1.5 * IQR)) | (df[numeric_cols] > (Q3 + 1.5 * IQR))).any(axis=1)]

# Remove 'Id' from correlation if it exists
if 'Id' in df.columns:
    df = df.drop('Id', axis=1)

# Updated numeric columns after engineering
numeric_cols = df.select_dtypes(include=['number']).columns

# Correlation Heatmap (only features correlated with Price above threshold)
corr_matrix = df[numeric_cols].corr()
strong_corr = corr_matrix['Price'].abs().sort_values(ascending=False)
filtered_features = strong_corr[strong_corr > 0].index 

# Filter the correlation matrix to include only strong features
filtered_corr_matrix = df[filtered_features].corr()

# Plot heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(filtered_corr_matrix, annot=True, cmap='RdBu_r', center=0, fmt=".2f")
plt.title("Correlation Heatmap of Features Strongly Correlated with Price")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


# Additional Visualizations
# Price distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Price'], kde=True, bins=30)
plt.title("Distribution of House Prices")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.ticklabel_format(style='plain', axis='x')  # Show full numbers instead of scientific notation
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Get the top features most correlated with Price (excluding Price itself)
top_features = filtered_features.drop("Price", errors='ignore').tolist()

# Plot Price vs each of the top 3 features using boxplots
for feature in top_features[:3]:
    plt.figure(figsize=(8, 5))

    # Check if the feature is numeric
    if pd.api.types.is_numeric_dtype(df[feature]):
        # Bin numeric features to make boxplot clearer
        df['binned'] = pd.qcut(df[feature], q=4, duplicates='drop')  # Quartiles
        sns.boxplot(x='binned', y='Price', data=df)
        plt.xlabel(f'{feature} (binned)')
        df.drop('binned', axis=1, inplace=True)
    else:
        # For categorical features
        sns.boxplot(x=feature, y='Price', data=df)
        plt.xlabel(feature)

   
    plt.title(f'Price Distribution by {feature}')
    plt.ylabel('Price')
    plt.xticks(rotation=45)
    plt.ticklabel_format(style='plain', axis='y')  # show actual numbers
    plt.tight_layout()
    plt.show()


# Prepare data for ML
X = df.drop("Price", axis=1)
y = df["Price"]

# Drop Id column if it exists
if "Id" in X.columns:
    X = X.drop("Id", axis=1)

# One-hot encoding for categoricals
X = pd.get_dummies(X, drop_first=True)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Models
models = {
    "Linear Regression": LinearRegression(positive=True),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "Support Vector Regressor": SVR(),
    "KNN Regressor": KNeighborsRegressor(n_neighbors=5)
}

# Training & Evaluation
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    results[name] = {"MAE": mae, "MSE": mse, "RMSE": rmse}

# Print metrics
for model, metrics in results.items():
    print(f"Model: {model}")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.2f}")
    print()

# Comparison plots by different metrics
metrics = ["MAE", "MSE", "RMSE"]

for metric in metrics:
    values = [results[m][metric] for m in results.keys()]
    
    plt.figure(figsize=(8, 5))
    sns.barplot(x=list(results.keys()), y=values)
    plt.ylabel(metric)
    plt.title(f"Model Comparison by {metric}")
    plt.show()


# Function to make prediction from user input
def predict_price(area, bedrooms, bathrooms, floors, year_built, location, condition, garage):
    input_dict = {
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Floors": [floors],
        "Year Built": [year_built],
        "Location": [location],
        "Condition": [condition],
        "Garage": [garage],
    }

    # Create DataFrame and encode/scale like training data
    input_df = pd.DataFrame(input_dict)
    if 'house_age' in df.columns:
        input_df["house_age"] = 2025 - input_df["Year Built"]

    input_df = input_df.drop("Year Built", axis=1)

    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=X.columns, fill_value=0)
    input_scaled = scaler.transform(input_df)

    pred = models["Gradient Boosting"].predict(input_scaled)[0]
    return f"Predicted Price: ${pred:,.2f}"

# Build Gradio interface
interface = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Slider(500, 5000, label="Area (sqft)"),
        gr.Slider(1, 5, step=1, label="Bedrooms"),
        gr.Slider(1, 4, step=1, label="Bathrooms"),
        gr.Slider(1, 3, step=1, label="Floors"),
        gr.Slider(1900, 2025, step=1, label="Year Built"),
        gr.Dropdown(["urban", "suburban", "rural", "downtown"], label="Location"),
        gr.Dropdown(["Excellent", "Good", "Fair", "Poor"], label="Condition"),
        gr.Dropdown([0, 1], label="Garage (0 = No, 1 = Yes)"),
    ],
    outputs="text",
    title="House Price Predictor"
)

interface.launch()
