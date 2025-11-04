"""
Ejercicio 3: Dataset "Iris"
Objetivo: Implementar un flujo completo de preprocesamiento y visualizar resultados.

Pasos:
1. Cargar el dataset desde sklearn.datasets
2. Convertirlo en un DataFrame y agregar los nombres de las columnas
3. Aplicar estandarización con StandardScaler()
4. Dividir el dataset (70% entrenamiento, 30% prueba)
5. Graficar la distribución de dos características diferenciadas por clase
Salida esperada:
• Gráfico de dispersión con colores por clase
• Estadísticas descriptivas del dataset estandarizado
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 1. Cargar el dataset desde sklearn
print("="*60)
print("EJERCICIO 3: IRIS DATASET")
print("="*60)

print("\n1. Cargando Dataset Iris desde sklearn.datasets")
iris = load_iris()
print(f"✅ Dataset cargado exitosamente")
print(f"Número de muestras: {iris.data.shape[0]}")
print(f"Número de características: {iris.data.shape[1]}")
print(f"Clases: {iris.target_names}")

# 2. Convertir en DataFrame y agregar nombres de columnas
print("\n2. Conversión a DataFrame")
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target
df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print(f"Columnas del DataFrame: {list(df.columns)}")
print(f"\nPrimeras 5 filas:")
print(df.head())

print(f"\nDistribución de clases:")
print(df['species'].value_counts())

# Separar características (X) y variable objetivo (y)
X = df[iris.feature_names].values
y = df['target'].values

print(f"\nShape de X: {X.shape}")
print(f"Shape de y: {y.shape}")

# 3. Aplicar estandarización con StandardScaler
print("\n3. Estandarización con StandardScaler")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"✅ Estandarización completada")
print(f"Media después de escalar (debería ser ~0): {X_scaled.mean(axis=0)}")
print(f"Desviación estándar después de escalar (debería ser ~1): {X_scaled.std(axis=0)}")

# Crear DataFrame con datos estandarizados
df_scaled = pd.DataFrame(X_scaled, columns=iris.feature_names)
df_scaled['target'] = y
df_scaled['species'] = df['species']

# 4. Dividir el dataset (70% entrenamiento, 30% prueba)
print("\n4. División Train/Test (70/30)")
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.30, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

# Estadísticas descriptivas del dataset estandarizado
print("\n5. Estadísticas Descriptivas del Dataset Estandarizado")
stats = df_scaled[iris.feature_names].describe()
print(stats)

# 5. Graficar sepal length vs petal length diferenciadas por clase
print("\n6. Generación de Gráfico de Dispersión")
plt.figure(figsize=(10, 6))

# Graficar cada clase con un color diferente
colors = ['red', 'green', 'blue']
especies = ['setosa', 'versicolor', 'virginica']

for i, (color, especie) in enumerate(zip(colors, especies)):
    mask = df_scaled['target'] == i
    plt.scatter(
        df_scaled.loc[mask, 'sepal length (cm)'],
        df_scaled.loc[mask, 'petal length (cm)'],
        c=color,
        label=especie,
        alpha=0.6,
        edgecolors='black',
        s=100
    )

plt.xlabel('Sepal Length (estandarizado)', fontsize=12)
plt.ylabel('Petal Length (estandarizado)', fontsize=12)
plt.title('Iris Dataset: Sepal Length vs Petal Length\n(Datos Estandarizados)', fontsize=14, fontweight='bold')
plt.legend(title='Especies', fontsize=10)
plt.grid(True, alpha=0.3)
plt.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
plt.axvline(x=0, color='gray', linestyle='--', linewidth=0.5)

# Guardar la figura
plt.tight_layout()
plt.savefig('../Archive/iris_scatter.png', dpi=300, bbox_inches='tight')
print(f"✅ Gráfico guardado en: Archive/iris_scatter.png")

# También mostrar el gráfico (se puede comentar si no se quiere mostrar en consola)
# plt.show()

# Análisis adicional: correlación entre características
print("\n7. Análisis de Correlación entre Características")
correlation = df[iris.feature_names].corr()
print(correlation)

print("\nCaracterísticas más correlacionadas:")
# Encontrar la correlación más alta (excluyendo la diagonal)
corr_pairs = []
for i in range(len(correlation.columns)):
    for j in range(i+1, len(correlation.columns)):
        corr_pairs.append((
            correlation.columns[i],
            correlation.columns[j],
            correlation.iloc[i, j]
        ))

corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
for feat1, feat2, corr_val in corr_pairs[:3]:
    print(f"• {feat1} ↔ {feat2}: {corr_val:.3f}")

# Resumen final
print("\n" + "="*60)
print("RESULTADOS FINALES")
print("="*60)
print(f"✅ Dataset Iris procesado exitosamente")
print(f"✅ {iris.data.shape[0]} muestras de flores")
print(f"✅ {iris.data.shape[1]} características estandarizadas")
print(f"✅ 3 especies: setosa, versicolor, virginica")
print(f"✅ División: 70% train ({X_train.shape[0]} muestras), 30% test ({X_test.shape[0]} muestras)")
print(f"✅ Gráfico de dispersión generado")
print(f"\nPrimeros 5 registros de X_train estandarizado:")
print(pd.DataFrame(X_train[:5], columns=iris.feature_names))
