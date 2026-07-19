# ============================================
# RESTAURANT REVENUE PREDICTOR
# Part 1
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

print("="*60)
print("Restaurant Revenue Predictor")
print("="*60)

# ---------------------------------
# CREATE DATASET IF NOT EXISTS
# ---------------------------------

if not os.path.exists("dataset.csv"):

    data = {

        "Weather":[
            "Sunny","Sunny","Rainy","Cloudy","Sunny",
            "Rainy","Cloudy","Sunny","Sunny","Rainy",
            "Cloudy","Sunny","Rainy","Cloudy","Sunny",
            "Rainy","Cloudy","Sunny","Rainy","Cloudy"
        ],

        "Weekend":[
            0,1,0,0,1,
            1,1,0,1,0,
            0,1,0,1,1,
            1,0,0,0,1
        ],

        "Holiday":[
            0,0,0,0,1,
            0,0,0,0,1,
            0,1,0,0,0,
            0,0,1,0,1
        ],

        "Event":[
            0,1,0,1,1,
            0,1,0,1,0,
            0,1,0,1,1,
            0,0,1,0,1
        ],

        "Customers":[
            120,210,80,150,260,
            100,180,130,220,90,
            140,280,70,200,240,
            110,160,230,95,250
        ],

        "Revenue":[
            24000,45000,15000,31000,56000,
            19000,39000,26000,47000,17000,
            29000,61000,14000,42000,51000,
            21000,33000,50000,18000,54000
        ]
    }

    pd.DataFrame(data).to_csv(
        "dataset.csv",
        index=False
    )

    print("Dataset Created Successfully!")

# ---------------------------------
# LOAD DATASET
# ---------------------------------

df = pd.read_csv("dataset.csv")

print("\nDataset Loaded\n")

print(df.head())

# ---------------------------------
# LABEL ENCODING
# ---------------------------------

encoder = LabelEncoder()

df["Weather"] = encoder.fit_transform(
    df["Weather"]
)

print("\nWeather Encoding")

for c,v in zip(
    encoder.classes_,
    encoder.transform(encoder.classes_)
):
    print(c,"=",v)

# ---------------------------------
# FEATURES
# ---------------------------------

X = df[[
    "Weather",
    "Weekend",
    "Holiday",
    "Event",
    "Customers"
]]

y = df["Revenue"]

# ---------------------------------
# TRAIN TEST SPLIT
# ---------------------------------

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples :",len(X_train))
print("Testing Samples :",len(X_test))
# ============================================
# PART 2 : TRAIN MODEL
# ============================================

print("\nTraining Linear Regression Model...")

model = LinearRegression()

model.fit(X_train, y_train)

print("Model Trained Successfully!")

# ---------------------------------
# PREDICTION
# ---------------------------------

prediction = model.predict(X_test)

print("\nPredictions Completed!")

# ---------------------------------
# MODEL EVALUATION
# ---------------------------------

mae = mean_absolute_error(y_test, prediction)

r2 = r2_score(y_test, prediction)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print("Mean Absolute Error :", round(mae,2))
print("R2 Score :", round(r2,2))

# ---------------------------------
# SAVE MODEL
# ---------------------------------

joblib.dump(model,"restaurant_model.pkl")

print("\nModel Saved Successfully!")

# ---------------------------------
# PREDICTION TABLE
# ---------------------------------

results = pd.DataFrame({

    "Actual Revenue":y_test.values,

    "Predicted Revenue":prediction.round(2)

})

print("\nPrediction Results")

print(results)

results.to_csv(

    "prediction_report.csv",

    index=False

)

print("\nPrediction Report Saved!")

# ---------------------------------
# FEATURE IMPORTANCE
# ---------------------------------

features = [

    "Weather",

    "Weekend",

    "Holiday",

    "Event",

    "Customers"

]

coef = model.coef_

importance = pd.DataFrame({

    "Feature":features,

    "Coefficient":coef

})

print("\nFeature Importance")

print(importance)

# ---------------------------------
# REVENUE GRAPH
# ---------------------------------

plt.figure(figsize=(10,5))

plt.plot(

    results["Actual Revenue"],

    marker="o",

    linewidth=2,

    label="Actual Revenue"

)

plt.plot(

    results["Predicted Revenue"],

    marker="x",

    linewidth=2,

    label="Predicted Revenue"

)

plt.title("Actual vs Predicted Revenue")

plt.xlabel("Test Samples")

plt.ylabel("Revenue")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("revenue_chart.png")

plt.show()

print("\nRevenue Chart Saved Successfully!")
# ============================================
# PART 3 : USER PREDICTION
# ============================================

print("\n")
print("="*60)
print("PREDICT NEW RESTAURANT REVENUE")
print("="*60)

weather = input("Weather (Sunny/Rainy/Cloudy): ").capitalize()

weekend = int(input("Weekend? (1=Yes, 0=No): "))

holiday = int(input("Holiday? (1=Yes, 0=No): "))

event = int(input("Special Event? (1=Yes, 0=No): "))

customers = int(input("Expected Customers: "))

# ---------------------------------
# Convert Weather
# ---------------------------------

weather_dict = {
    "Cloudy":0,
    "Rainy":1,
    "Sunny":2
}

if weather not in weather_dict:
    print("\nInvalid Weather!")
    print("Using Sunny by default.")
    weather = "Sunny"

weather_value = weather_dict[weather]

# ---------------------------------
# Predict Revenue
# ---------------------------------

new_data = pd.DataFrame([[
    weather_value,
    weekend,
    holiday,
    event,
    customers
]], columns=[
    "Weather",
    "Weekend",
    "Holiday",
    "Event",
    "Customers"
])

predicted_revenue = model.predict(new_data)[0]

print("\n")
print("="*60)
print("PREDICTION RESULT")
print("="*60)

print(f"Weather           : {weather}")
print(f"Weekend           : {weekend}")
print(f"Holiday           : {holiday}")
print(f"Special Event     : {event}")
print(f"Customers         : {customers}")
print("-"*60)
print(f"Predicted Revenue : ₹ {predicted_revenue:.2f}")

# ---------------------------------
# Revenue Category
# ---------------------------------

if predicted_revenue >= 50000:
    category = "Excellent Business Day"

elif predicted_revenue >= 35000:
    category = "Good Business Day"

elif predicted_revenue >= 20000:
    category = "Average Business Day"

else:
    category = "Low Revenue Day"

print("Business Status   :", category)

# ---------------------------------
# Save Prediction
# ---------------------------------

prediction = pd.DataFrame({
    "Weather":[weather],
    "Weekend":[weekend],
    "Holiday":[holiday],
    "Event":[event],
    "Customers":[customers],
    "Predicted Revenue":[round(predicted_revenue,2)],
    "Business Status":[category]
})

prediction.to_csv("latest_prediction.csv", index=False)

print("\nPrediction saved as latest_prediction.csv")

print("\n")
print("="*60)
print("THANK YOU FOR USING")
print("RESTAURANT REVENUE PREDICTOR")
print("="*60)
# ============================================
# PART 4 : ADVANCED MODEL COMPARISON
# ============================================

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

print("\n")
print("="*60)
print("ADVANCED MODEL COMPARISON")
print("="*60)

# Create Models
linear = LinearRegression()

tree = DecisionTreeRegressor(random_state=42)

forest = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

models = {
    "Linear Regression": linear,
    "Decision Tree": tree,
    "Random Forest": forest
}

scores = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    score = r2_score(y_test, pred)

    scores[name] = score

    print(f"{name:20}  R² = {score:.4f}")

# -----------------------------------------
# BEST MODEL
# -----------------------------------------

best_model = max(scores, key=scores.get)

print("\nBest Model :", best_model)

best = models[best_model]

future = pd.DataFrame([[
    weather_value,
    weekend,
    holiday,
    event,
    customers
]], columns=[
    "Weather",
    "Weekend",
    "Holiday",
    "Event",
    "Customers"
])

future_prediction = best.predict(future)[0]

print("\nPrediction Using Best Model")
print("--------------------------------")

print(f"Predicted Revenue : ₹ {future_prediction:.2f}")

# -----------------------------------------
# GRAPH
# -----------------------------------------

plt.figure(figsize=(8,5))

plt.bar(
    scores.keys(),
    scores.values()
)

plt.title("Model Accuracy Comparison")

plt.ylabel("R² Score")

plt.xticks(rotation=15)

plt.tight_layout()

plt.show()

# -----------------------------------------
# SAVE BEST MODEL
# -----------------------------------------

joblib.dump(best, "best_restaurant_model.pkl")

print("\nBest Model Saved Successfully!")
# ============================================
# PART 5 : PROFESSIONAL ANALYTICS
# ============================================

print("\n")
print("="*60)
print("ADVANCED ANALYTICS")
print("="*60)

# ------------------------------------
# Feature Importance
# ------------------------------------

try:

    if hasattr(best, "feature_importances_"):

        importance = pd.DataFrame({

            "Feature": X.columns,

            "Importance": best.feature_importances_

        })

        print("\nFeature Importance\n")

        print(importance)

        plt.figure(figsize=(8,5))

        plt.bar(
            importance["Feature"],
            importance["Importance"]
        )

        plt.title("Feature Importance")

        plt.xlabel("Features")

        plt.ylabel("Importance")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig("feature_importance.png")

        plt.show()

except:

    print("Feature importance available only for Tree models.")

# ------------------------------------
# Revenue Distribution
# ------------------------------------

plt.figure(figsize=(8,5))

plt.hist(
    df["Revenue"],
    bins=10
)

plt.title("Revenue Distribution")

plt.xlabel("Revenue")

plt.ylabel("Frequency")

plt.grid(True)

plt.tight_layout()

plt.savefig("revenue_distribution.png")

plt.show()

print("\nRevenue Distribution Saved!")

# ------------------------------------
# Dataset Statistics
# ------------------------------------

print("\nDataset Statistics")

print(df.describe())

# ------------------------------------
# Correlation Matrix
# ------------------------------------

print("\nCorrelation Matrix")

print(df.corr(numeric_only=True))

# ------------------------------------
# Export Excel Report
# ------------------------------------

try:

    with pd.ExcelWriter("Restaurant_Report.xlsx") as writer:

        df.to_excel(
            writer,
            sheet_name="Dataset",
            index=False
        )

        results.to_excel(
            writer,
            sheet_name="Predictions",
            index=False
        )

        importance.to_excel(
            writer,
            sheet_name="Feature Importance",
            index=False
        )

    print("\nExcel Report Saved Successfully!")

except:

    print("\nInstall openpyxl to export Excel")

# ------------------------------------
# Prediction History
# ------------------------------------

history = pd.DataFrame({

    "Weather":[weather],

    "Weekend":[weekend],

    "Holiday":[holiday],

    "Event":[event],

    "Customers":[customers],

    "Predicted Revenue":[future_prediction]

})

if os.path.exists("prediction_history.csv"):

    old = pd.read_csv("prediction_history.csv")

    history = pd.concat(
        [old, history],
        ignore_index=True
    )

history.to_csv(
    "prediction_history.csv",
    index=False
)

print("\nPrediction History Updated!")

# ------------------------------------
# Final Dashboard Summary
# ------------------------------------

print("\n")
print("="*60)

print("PROJECT SUMMARY")

print("="*60)

print("Dataset Size :", len(df))

print("Best Model :", best_model)

print("Accuracy :", round(scores[best_model],4))

print("Prediction : ₹", round(future_prediction,2))

print("History File : prediction_history.csv")

print("Excel Report : Restaurant_Report.xlsx")

print("Revenue Graph : revenue_chart.png")

print("Feature Graph : feature_importance.png")

print("Distribution Graph : revenue_distribution.png")

print("="*60)

print("\nRestaurant Revenue Predictor Completed Successfully!")