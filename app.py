# ============================================================
# SALEM FLOWER MARKET – A TO Z PREDICTION & VISUALIZATION APP
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# Optional XGBoost
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except:
    XGBOOST_AVAILABLE = False

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Salem Flower Market App", layout="wide")
st.title("Flower Market – Demand & Price Prediction")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("salem_flower_market_2025-4.csv")

df = load_data()
df.columns = df.columns.str.strip()

st.subheader(" Dataset Preview")
st.dataframe(df.head(20))

# -------------------------------------------------
# SAFE COLUMN HANDLING
# -------------------------------------------------
def ensure_column(col, default="No"):
    if col not in df.columns:
        df[col] = default

ensure_column("Festival")
ensure_column("Wedding")
ensure_column("Holiday")

if "Weekend" not in df.columns:
    if "Weekend_Days" in df.columns:
        df["Weekend"] = df["Weekend_Days"]
    else:
        df["Weekend"] = "No"

for col in ["Festival", "Wedding", "Holiday", "Weekend"]:
    df[col] = df[col].astype(str).map({"Yes": 1, "No": 0}).fillna(0)

# -------------------------------------------------
# DATE & SEASON HANDLING
# -------------------------------------------------
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Month"] = df["Date"].dt.month

season_map = {
    "Dec": "Winter", "Jan": "Winter", "Feb": "Winter",
    "Mar": "Summer", "Apr": "Summer", "May": "Summer", "Jun": "Summer",
    "Jul": "Monsoon", "Aug": "Monsoon", "Sep": "Monsoon",
    "Oct": "Autumn", "Nov": "Autumn"
}

df["Season"] = df["Date"].dt.strftime("%b").map(season_map)
valid_seasons = ["Winter", "Summer", "Monsoon", "Autumn"]
df = df[df["Season"].isin(valid_seasons)]

# -------------------------------------------------
# ENCODING
# -------------------------------------------------
le_flower = LabelEncoder()
le_season = LabelEncoder()
le_supplier = LabelEncoder()

df["Flower_Encoded"] = le_flower.fit_transform(df["Flower_Type"])
df["Season_Encoded"] = le_season.fit_transform(df["Season"])
df["Supplier_Encoded"] = le_supplier.fit_transform(df["Supplier"])

# -------------------------------------------------
# VISUALIZATION SECTION
# -------------------------------------------------
st.header("Data Visualizations")

# 1️⃣ Flower-wise Demand
st.subheader(" Flower-wise Demand")
fig1, ax1 = plt.subplots()
df.groupby("Flower_Type")["Quantity_Sold_kg"].sum().plot(kind="bar", ax=ax1)
ax1.set_ylabel("Quantity (kg)")
st.pyplot(fig1)

# 2️⃣ Revenue by Flower
st.subheader(" Flower-wise Revenue")
df["Revenue"] = df["Quantity_Sold_kg"] * df["Retail_Price_per_kg"]
fig2, ax2 = plt.subplots()
df.groupby("Flower_Type")["Revenue"].sum().plot(kind="bar", ax=ax2)
ax2.set_ylabel("Revenue ₹")
st.pyplot(fig2)

# 3️⃣ Season-wise Demand (Pie)
st.subheader(" Season-wise Demand (4 Seasons)")
season_demand = (
    df.groupby("Season")["Quantity_Sold_kg"]
    .sum()
    .reindex(valid_seasons)
)
season_demand = season_demand[season_demand > 0]

fig3, ax3 = plt.subplots()
ax3.pie(
    season_demand,
    labels=season_demand.index,
    autopct="%1.1f%%",
    startangle=90
)
ax3.axis("equal")
st.pyplot(fig3)

# 4️⃣ ✅ NEW: SEASON-WISE FLOWER DEMAND (GROUPED BAR)
st.subheader(" Season-wise Flower Demand")

season_flower = (
    df.groupby(["Season", "Flower_Type"])["Quantity_Sold_kg"]
    .sum()
    .unstack()
    .fillna(0)
)

fig4, ax4 = plt.subplots(figsize=(12, 6))
season_flower.T.plot(kind="bar", ax=ax4)
ax4.set_ylabel("Quantity Sold (kg)")
ax4.set_xlabel("Flower Type")
ax4.set_title("Season-wise Flower Demand")
ax4.legend(title="Season")
st.pyplot(fig4)

# -------------------------------------------------
# FEATURES & TARGET
# -------------------------------------------------
features = [
    "Flower_Encoded",
    "Season_Encoded",
    "Supplier_Encoded",
    "Wholesale_Price_per_kg",
    "Festival",
    "Wedding",
    "Holiday",
    "Weekend",
    "Month"
]

X = df[features]
y_demand = df["Quantity_Sold_kg"]
y_price = df["Retail_Price_per_kg"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_demand, test_size=0.2, random_state=42
)

# -------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42)
}

if XGBOOST_AVAILABLE:
    models["XGBoost"] = XGBRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        random_state=42
    )

st.header(" Demand Prediction – Model Comparison")

results = []
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results.append([
        name,
        mean_absolute_error(y_test, preds),
        r2_score(y_test, preds)
    ])
    trained_models[name] = model

results_df = pd.DataFrame(results, columns=["Model", "MAE", "R2 Score"])
st.dataframe(results_df)

best_model_name = results_df.sort_values("R2 Score", ascending=False).iloc[0]["Model"]
best_demand_model = trained_models[best_model_name]
st.success(f" Best Demand Model: {best_model_name}")

# -------------------------------------------------
# PRICE MODEL
# -------------------------------------------------
price_model = RandomForestRegressor(random_state=42)
price_model.fit(X, y_price)

# -------------------------------------------------
# LIVE PREDICTION
# -------------------------------------------------
st.header(" Live Prediction")

flower_input = st.selectbox("Flower Type", le_flower.classes_)
season_input = st.selectbox("Season", valid_seasons)
supplier_input = st.selectbox("Supplier", le_supplier.classes_)

wholesale_price = st.number_input("Wholesale Price ₹", min_value=1)
festival = st.selectbox("Festival", ["No", "Yes"])
wedding = st.selectbox("Wedding", ["No", "Yes"])
holiday = st.selectbox("Holiday", ["No", "Yes"])
weekend = st.selectbox("Weekend", ["No", "Yes"])
month = st.slider("Month", 1, 12, 1)

input_df = pd.DataFrame([[
    le_flower.transform([flower_input])[0],
    le_season.transform([season_input])[0],
    le_supplier.transform([supplier_input])[0],
    wholesale_price,
    1 if festival == "Yes" else 0,
    1 if wedding == "Yes" else 0,
    1 if holiday == "Yes" else 0,
    1 if weekend == "Yes" else 0,
    month
]], columns=features)

pred_demand = best_demand_model.predict(input_df)[0]
pred_price = price_model.predict(input_df)[0]

st.success(f" Predicted Demand: {pred_demand:.2f} kg")
st.success(f"Predicted Retail Price: ₹{pred_price:.2f}")
