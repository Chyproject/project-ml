import pandas as pd
import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# load data
df = pd.read_csv("data/processed/data_clean.csv")

X = df.drop("Yield", axis=1)
y = df["Yield"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run():
    # model = RandomForestRegressor(
    #     n_estimators=100,
    #     max_depth=10,
    #     random_state=42
    # )
    # tunning model
    model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # log parameter
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 10)

    # log metric
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)

    # log model
    mlflow.sklearn.log_model(model, "model")

    print("RMSE:", rmse)
    print("MAE :", mae)
    print("R2  :", r2)

    # simpan model
    import joblib
    import os

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")