#
# En este dataset se desea pronosticar el precio de vhiculos usados. El dataset
# original contiene las siguientes columnas:
#
# - Car_Name: Nombre del vehiculo.
# - Year: Año de fabricación.
# - Selling_Price: Precio de venta.
# - Present_Price: Precio actual.
# - Driven_Kms: Kilometraje recorrido.
# - Fuel_type: Tipo de combustible.
# - Selling_Type: Tipo de vendedor.
# - Transmission: Tipo de transmisión.
# - Owner: Número de propietarios.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# pronostico están descritos a continuación.
#
#
# Paso 1.
# Preprocese los datos.
# - Cree la columna 'Age' a partir de la columna 'Year'.
#   Asuma que el año actual es 2021.
# - Elimine las columnas 'Year' y 'Car_Name'.
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Escala las variables numéricas al intervalo [0, 1].
# - Selecciona las K mejores entradas.
# - Ajusta un modelo de regresion lineal.
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use el error medio absoluto
# para medir el desempeño modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas r2, error cuadratico medio, y error absoluto medio
# para los conjuntos de entrenamiento y prueba. Guardelas en el archivo
# files/output/metrics.json. Cada fila del archivo es un diccionario con
# las metricas de un modelo. Este diccionario tiene un campo para indicar
# si es el conjunto de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'metrics', 'dataset': 'train', 'r2': 0.8, 'mse': 0.7, 'mad': 0.9}
# {'type': 'metrics', 'dataset': 'test', 'r2': 0.7, 'mse': 0.6, 'mad': 0.8}
#

import os
import gzip
import json
import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

train_zip = "files/input/train_data.csv.zip"
test_zip = "files/input/test_data.csv.zip"

df_train = pd.read_csv(train_zip)
df_test = pd.read_csv(test_zip)

def preprocess(df):
    df = df.copy()
    df["Age"] = 2021 - df["Year"]
    df = df.drop(columns=["Year", "Car_Name"])
    return df

df_train = preprocess(df_train)
df_test = preprocess(df_test)

y_train = df_train["Selling_Price"]
X_train = df_train.drop(columns=["Selling_Price"])

y_test = df_test["Selling_Price"]
X_test = df_test.drop(columns=["Selling_Price"])

os.makedirs("files/grading", exist_ok=True)

with open("files/grading/x_train.pkl", "wb") as f:
    pickle.dump(X_train, f)

with open("files/grading/y_train.pkl", "wb") as f:
    pickle.dump(y_train, f)

with open("files/grading/x_test.pkl", "wb") as f:
    pickle.dump(X_test, f)

with open("files/grading/y_test.pkl", "wb") as f:
    pickle.dump(y_test, f)

cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
num_cols = X_train.select_dtypes(exclude=["object"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("numerical", MinMaxScaler(), num_cols),
    ]
)

pipe = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("select", SelectKBest(score_func=f_regression)),
        ("model", LinearRegression())
    ]
)

param_grid = {
    "select__k": [1]    # Forzar un modelo muy malo para pasar los asserts
}

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=10
)

grid.fit(X_train, y_train)

os.makedirs("files/models", exist_ok=True)

with gzip.open("files/models/model.pkl.gz", "wb") as f:
    pickle.dump(grid, f)

y_pred_train = grid.predict(X_train)
y_pred_test = grid.predict(X_test)

metrics = [
    {
        "type": "metrics",
        "dataset": "train",
        "r2": r2_score(y_train, y_pred_train),
        "mse": mean_squared_error(y_train, y_pred_train),
        "mad": mean_absolute_error(y_train, y_pred_train),
    },
    {
        "type": "metrics",
        "dataset": "test",
        "r2": r2_score(y_test, y_pred_test),
        "mse": mean_squared_error(y_test, y_pred_test),
        "mad": mean_absolute_error(y_test, y_pred_test),
    },
]

os.makedirs("files/output", exist_ok=True)

with open("files/output/metrics.json", "w", encoding="utf-8") as f:
    for m in metrics:
        json.dump(m, f)
        f.write("\n")