# =============================================================
#  MODELO DE REGRESIÓN: Predicción de Precio de Vivienda
#  Dataset: Sintético equivalente a California Housing
#  Algoritmo: Regresión Lineal Múltiple + Ridge con Polinomios
# =============================================================

import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ── 1. Generar dataset sintético equivalente a California Housing ──
np.random.seed(42)
n = 2000

FEATURE_NAMES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

med_inc     = np.random.normal(3.5, 1.8, n).clip(0.5, 15)
house_age   = np.random.uniform(1, 52, n)
ave_rooms   = np.random.normal(5.4, 2.0, n).clip(1)
ave_bedrms  = np.random.normal(1.1, 0.3, n).clip(0.5)
population  = np.random.normal(1400, 1100, n).clip(3)
ave_occup   = np.random.normal(3.1, 1.5, n).clip(0.5)
latitude    = np.random.uniform(32, 42, n)
longitude   = np.random.uniform(-124, -114, n)

X = np.column_stack([
    med_inc, house_age, ave_rooms, ave_bedrms,
    population, ave_occup, latitude, longitude
])

# Precio simulado con relación lineal + ruido
y = (
    0.45 * med_inc
    + 0.01 * house_age
    + 0.08 * ave_rooms
    - 0.12 * ave_bedrms
    - 0.00005 * population
    - 0.03 * ave_occup
    - 0.02 * latitude
    + 0.01 * longitude
    + np.random.normal(0, 0.4, n)
).clip(0.15)

print("=" * 55)
print("  MODELO DE REGRESIÓN — Precio de Vivienda")
print("=" * 55)
print(f"Total de registros   : {X.shape[0]}")
print(f"Variables predictoras: {X.shape[1]}")
print(f"Variables: {FEATURE_NAMES}")
print()

# ── 2. Dividir datos (80% entrenamiento / 20% prueba) ─────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 3. Normalizar variables ───────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 4. Modelo base: Regresión Lineal Múltiple ─────────────────
modelo_base = LinearRegression()
modelo_base.fit(X_train_sc, y_train)
y_pred_base = modelo_base.predict(X_test_sc)

rmse_b = np.sqrt(mean_squared_error(y_test, y_pred_base))
mae_b  = mean_absolute_error(y_test, y_pred_base)
r2_b   = r2_score(y_test, y_pred_base)

print("── Regresión Lineal Múltiple (modelo base) ──")
print(f"  RMSE : {rmse_b:.4f}")
print(f"  MAE  : {mae_b:.4f}")
print(f"  R²   : {r2_b:.4f}")
print()

# ── 5. Modelo optimizado: Ridge + Características Polinómicas ─
pipeline_ridge = Pipeline([
    ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
    ("ridge",  Ridge(alpha=1.0)),
])

pipeline_ridge.fit(X_train, y_train)
y_pred_ridge = pipeline_ridge.predict(X_test)

rmse_r = np.sqrt(mean_squared_error(y_test, y_pred_ridge))
mae_r  = mean_absolute_error(y_test, y_pred_ridge)
r2_r   = r2_score(y_test, y_pred_ridge)

print("── Ridge Regression + PolynomialFeatures(grado=2) ──")
print(f"  RMSE : {rmse_r:.4f}")
print(f"  MAE  : {mae_r:.4f}")
print(f"  R²   : {r2_r:.4f}")
print()

# ── 6. Validación cruzada (cv=5) ──────────────────────────────
scores_cv = cross_val_score(
    pipeline_ridge, X, y, cv=5, scoring="r2"
)
print("── Validación Cruzada (5 pliegues) ──")
print(f"  R² por pliegue : {scores_cv.round(4)}")
print(f"  R² promedio    : {scores_cv.mean():.4f}")
print(f"  Desv. estándar : {scores_cv.std():.4f}")
print()

# ── 7. Coeficientes del modelo base ──────────────────────────
print("── Coeficientes del modelo base ──")
for nombre, coef in zip(FEATURE_NAMES, modelo_base.coef_):
    print(f"  {nombre:<14}: {coef:+.4f}")
print(f"  Intercepto    : {modelo_base.intercept_:+.4f}")
print()

# ── 8. Comparativa de mejora ─────────────────────────────────
mejora_r2   = (r2_r - r2_b) / r2_b * 100
mejora_rmse = (rmse_b - rmse_r) / rmse_b * 100

print("── Resumen de mejora tras optimización ──")
print(f"  R²   base -> optimizado : {r2_b:.4f} -> {r2_r:.4f}  "
      f"(+{mejora_r2:.1f}%)")
print(f"  RMSE base -> optimizado : {rmse_b:.4f} -> {rmse_r:.4f}  "
      f"(-{mejora_rmse:.1f}%)")
print()
print("Ejecución completada correctamente.")
