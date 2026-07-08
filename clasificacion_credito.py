# =============================================================
#  MODELO DE CLASIFICACIÓN: Detección de Riesgo Crediticio
#  Dataset: Sintético (representativo de banca real)
#  Algoritmo: Random Forest + GridSearchCV
# =============================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ── 1. Generar dataset sintético ─────────────────────────────
np.random.seed(42)
n = 1000

df = pd.DataFrame({
    "edad"             : np.random.randint(20, 71, n),
    "ingresos"         : np.random.normal(30, 10, n).clip(5),
    "deuda_total"      : np.random.normal(50, 20, n).clip(0),
    "historial_credito": np.random.randint(300, 851, n),
    "num_creditos"     : np.random.randint(1, 10, n),
})

# Regla de negocio para generar la etiqueta
df["riesgo_alto"] = (
    (df["deuda_total"] > df["ingresos"] * 1.8) |
    (df["historial_credito"] < 500)
).astype(int)

X = df.drop("riesgo_alto", axis=1)
y = df["riesgo_alto"]

print("=" * 55)
print("  MODELO DE CLASIFICACIÓN — Riesgo Crediticio")
print("=" * 55)
print(f"Total de registros  : {len(df)}")
print(f"Distribución de clases:")
print(f"  Riesgo bajo (0) : {(y == 0).sum()}  "
      f"({(y == 0).mean()*100:.1f}%)")
print(f"  Riesgo alto (1) : {(y == 1).sum()}  "
      f"({(y == 1).mean()*100:.1f}%)")
print()

# ── 2. Dividir datos (70% entrenamiento / 30% prueba) ────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ── 3. Modelo base: Random Forest ────────────────────────────
modelo_base = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    class_weight="balanced",
    random_state=42
)
modelo_base.fit(X_train, y_train)
y_pred_base = modelo_base.predict(X_test)

print("── Random Forest (modelo base) ──")
print(f"  Accuracy : {accuracy_score(y_test, y_pred_base):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_base):.4f}")
print(f"  Recall   : {recall_score(y_test, y_pred_base):.4f}")
print(f"  F1-Score : {f1_score(y_test, y_pred_base):.4f}")
print()

print("  Matriz de Confusión (base):")
cm = confusion_matrix(y_test, y_pred_base)
print(f"                 Pred Bajo  Pred Alto")
print(f"  Real Bajo  :     {cm[0,0]:>4}       {cm[0,1]:>4}")
print(f"  Real Alto  :     {cm[1,0]:>4}       {cm[1,1]:>4}")
print()

print("  Reporte de Clasificación (base):")
print(classification_report(
    y_test, y_pred_base,
    target_names=["Riesgo Bajo", "Riesgo Alto"]
))

# ── 4. Optimización: GridSearchCV ────────────────────────────
param_grid = {
    "n_estimators": [100, 200],
    "max_depth"   : [4, 5, 7],
    "min_samples_split": [2, 5],
}

grid_search = GridSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=0
)
grid_search.fit(X_train, y_train)

mejor_modelo = grid_search.best_estimator_
y_pred_opt   = mejor_modelo.predict(X_test)

print("── Random Forest Optimizado (GridSearchCV) ──")
print(f"  Mejores hiperparámetros : {grid_search.best_params_}")
print(f"  Accuracy : {accuracy_score(y_test, y_pred_opt):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_opt):.4f}")
print(f"  Recall   : {recall_score(y_test, y_pred_opt):.4f}")
print(f"  F1-Score : {f1_score(y_test, y_pred_opt):.4f}")
print()

print("  Reporte de Clasificación (optimizado):")
print(classification_report(
    y_test, y_pred_opt,
    target_names=["Riesgo Bajo", "Riesgo Alto"]
))

# ── 5. Validación cruzada ────────────────────────────────────
scores_cv = cross_val_score(mejor_modelo, X, y, cv=5, scoring="f1")
print("── Validación Cruzada (5 pliegues) ──")
print(f"  F1 por pliegue : {scores_cv.round(4)}")
print(f"  F1 promedio    : {scores_cv.mean():.4f}")
print(f"  Desv. estándar : {scores_cv.std():.4f}")
print()

# ── 6. Importancia de variables ──────────────────────────────
importancias = pd.Series(
    mejor_modelo.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("── Importancia de Variables ──")
for var, imp in importancias.items():
    barra = "█" * int(imp * 50)
    print(f"  {var:<20}: {imp:.4f}  {barra}")
print()

# ── 7. Comparativa base vs optimizado ────────────────────────
f1_base = f1_score(y_test, y_pred_base)
f1_opt  = f1_score(y_test, y_pred_opt)
mejora  = (f1_opt - f1_base) / f1_base * 100

print("── Resumen de mejora tras optimización ──")
print(f"  F1  base -> optimizado : {f1_base:.4f} -> {f1_opt:.4f}  "
      f"(+{mejora:.1f}%)")
print()
print("Ejecución completada correctamente.")
