"""
Ejercicio 2: Procesamiento del Dataset "Student Performance"
Objetivo: Procesar los datos para un modelo que prediga la nota final (G3) de los estudiantes.

Pasos:
1. Cargar el dataset y analizar las variables categóricas
2. Eliminar duplicados y valores inconsistentes
3. Aplicar One Hot Encoding a las variables categóricas
4. Normalizar las variables numéricas (age, absences, G1, G2)
5. Separar los datos en X y y (características y variable objetivo)
6. Dividir en entrenamiento (80%) y prueba (20%)
Reto adicional: Analizar la correlación entre las notas G1, G2 y G3
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

# 1. Cargar el dataset
print("="*60)
print("EJERCICIO 2: STUDENT PERFORMANCE")
print("="*60)

dataset = pd.read_csv("../Archive/student-mat.csv")
print("\n1. Dataset Original Cargado")
print(f"Dimensiones: {dataset.shape}")
print(f"\nPrimeras 5 filas:")
print(dataset.head())
print(f"\nColumnas: {list(dataset.columns)}")

# Análisis de variables categóricas
categorical_cols = dataset.select_dtypes(include=['object']).columns.tolist()
print(f"\nVariables categóricas identificadas: {categorical_cols}")

# 2. Eliminar duplicados
print(f"\n2. Eliminación de Duplicados")
print(f"Filas antes: {len(dataset)}")
dataset = dataset.drop_duplicates()
print(f"Filas después: {len(dataset)}")
print(f"Duplicados eliminados: {dataset.duplicated().sum()}")

# Verificar valores inconsistentes (por ejemplo, notas fuera de rango 0-20)
print(f"\n3. Verificación de Valores Inconsistentes")
print(f"Rango de G1: {dataset['G1'].min()} - {dataset['G1'].max()}")
print(f"Rango de G2: {dataset['G2'].min()} - {dataset['G2'].max()}")
print(f"Rango de G3: {dataset['G3'].min()} - {dataset['G3'].max()}")

# Filtrar valores inconsistentes (G1, G2, G3 deben estar entre 0 y 20)
dataset = dataset[(dataset['G1'] >= 0) & (dataset['G1'] <= 20)]
dataset = dataset[(dataset['G2'] >= 0) & (dataset['G2'] <= 20)]
dataset = dataset[(dataset['G3'] >= 0) & (dataset['G3'] <= 20)]
print(f"Filas después de filtrar inconsistencias: {len(dataset)}")

# 5. Separar X e y ANTES de aplicar transformaciones
print(f"\n4. Separación de Variables")
y = dataset['G3'].values  # Variable objetivo
X = dataset.drop(columns=['G3'])  # Características
print(f"Variable objetivo (y): G3 - Nota final")
print(f"Shape de X: {X.shape}")
print(f"Shape de y: {y.shape}")

# 3. Aplicar One Hot Encoding a las variables categóricas
print(f"\n5. One Hot Encoding a Variables Categóricas")
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
print(f"Columnas a codificar: {categorical_cols}")

# Crear copia para no modificar el original
X_encoded = X.copy()

# Aplicar OneHotEncoder
encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
encoded_data = encoder.fit_transform(X_encoded[categorical_cols])

# Crear DataFrame con las columnas codificadas
encoded_cols = encoder.get_feature_names_out(categorical_cols)
encoded_df = pd.DataFrame(encoded_data, columns=encoded_cols, index=X_encoded.index)

# Eliminar columnas categóricas originales y agregar las codificadas
X_encoded = X_encoded.drop(columns=categorical_cols)
X_encoded = pd.concat([X_encoded, encoded_df], axis=1)

print(f"Dimensiones después de OneHot: {X_encoded.shape}")
print(f"Nuevas columnas creadas: {len(encoded_cols)}")

# 4. Normalizar las variables numéricas
print(f"\n6. Normalización de Variables Numéricas")
numeric_cols = ['age', 'absences', 'G1', 'G2']
print(f"Variables a normalizar: {numeric_cols}")

scaler = MinMaxScaler()
X_encoded[numeric_cols] = scaler.fit_transform(X_encoded[numeric_cols])
print(f"Normalización completada (MinMaxScaler - rango 0-1)")

# Convertir a array numpy
X_final = X_encoded.values

# 6. Dividir en entrenamiento (80%) y prueba (20%)
print(f"\n7. División Train/Test (80/20)")
X_train, X_test, y_train, y_test = train_test_split(X_final, y, test_size=0.20, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

# RETO ADICIONAL: Análisis de correlación entre G1, G2 y G3
print(f"\n8. RETO ADICIONAL: Análisis de Correlación")
print(f"Correlación entre notas:")
correlation_data = dataset[['G1', 'G2', 'G3']].corr()
print(correlation_data)

print(f"\nInterpretación:")
print(f"• Correlación G1-G3: {correlation_data.loc['G1', 'G3']:.3f}")
print(f"• Correlación G2-G3: {correlation_data.loc['G2', 'G3']:.3f}")
print(f"• Correlación G1-G2: {correlation_data.loc['G1', 'G2']:.3f}")

if correlation_data.loc['G2', 'G3'] > 0.8:
    print("✅ G2 tiene alta correlación con G3 (nota final)")
if correlation_data.loc['G1', 'G3'] > 0.7:
    print("✅ G1 tiene buena correlación con G3 (nota final)")

# Resumen final
print("\n" + "="*60)
print("RESULTADOS FINALES")
print("="*60)
print(f"✅ Datos preprocesados exitosamente")
print(f"✅ Variables categóricas: OneHot Encoding aplicado")
print(f"✅ Variables numéricas: Normalizadas (0-1)")
print(f"✅ División: 80% train, 20% test")
print(f"\nPrimeros 5 registros de X_train:")
print(pd.DataFrame(X_train[:5]))
