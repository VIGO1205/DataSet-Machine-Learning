"""
Ejercicio 1: Análisis del Dataset "Titanic"
Preprocesamiento siguiendo el estilo del profesor:
- Cargar dataset
- Eliminar columnas irrelevantes
- Imputar valores nulos con la media/moda
- Codificar variables categóricas (Sex, Embarked)
- Estandarizar variables numéricas (Age, Fare)
- Dividir en train/test (70/30)
- Mostrar dimensiones finales
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn import preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# 1. Cargar el dataset
dataset = pd.read_csv("../Archive/titanic.csv")
print("Dataset original:")
print(dataset.head())
print(f"\nDimensiones: {dataset.shape}")
print(f"Columnas: {list(dataset.columns)}")

# 2. Eliminar columnas irrelevantes (si existen: Name, Ticket, Cabin)
# En nuestro CSV solo tenemos 8 columnas relevantes, así que no hay que eliminar
# Si hubiera: dataset = dataset.drop(columns=['Name', 'Ticket', 'Cabin'], errors='ignore')

# 3. Separar matriz de variables independientes X y vector dependiente y
# Asumimos que 'supervivio' (survived) es la variable dependiente
if 'supervivio' in dataset.columns:
    target_col = 'supervivio'
elif 'survived' in dataset.columns:
    target_col = 'survived'
else:
    # Si no existe, usar la primera columna
    target_col = dataset.columns[0]

X = dataset.drop(columns=[target_col]).values
y = dataset[target_col].valuesr

print(f"\nX shape inicial: {X.shape}")
print(f"y shape inicial: {y.shape}")

# 4. Tratamiento de valores nulos (NAs)
# Imputar columnas numéricas con la media
# En el CSV actual las columnas son: clase, sexo, edad, hermanos_conyuge, padres_hijos, tarifa, embarcacion
# Identificamos columnas numéricas (asumimos índices en X)
# Para simplificar, imputamos en todas las columnas numéricas detectadas

# Primero: identificar qué columnas tienen números (excepto categóricas)
# En nuestro caso, edad (índice 2 en X si el orden es: clase, sexo, edad, hermanos, padres, tarifa, embarcacion)
# Vamos a recrear el DataFrame para identificar columnas correctamente

X_df = dataset.drop(columns=[target_col])
print(f"\nColumnas en X: {list(X_df.columns)}")

# Identificar columnas numéricas
numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
print(f"Columnas numéricas: {numeric_cols}")

# Imputar valores nulos en columnas numéricas con la media
if numeric_cols:
    imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
    X_df[numeric_cols] = imputer.fit_transform(X_df[numeric_cols])
    print(f"\nImputación completada en columnas: {numeric_cols}")

# 5. Codificar variables categóricas
# Identificar columnas categóricas (tipo object)
cat_cols = X_df.select_dtypes(include=['object']).columns.tolist()
print(f"Columnas categóricas: {cat_cols}")

# Codificar cada columna categórica con LabelEncoder
for col in cat_cols:
    le = preprocessing.LabelEncoder()
    X_df[col] = le.fit_transform(X_df[col].astype(str))
    print(f"Codificada columna '{col}': {list(le.classes_)}")

# Aplicar OneHotEncoder a la primera columna categórica (si existe)
# Seguimos el patrón del profesor: hacer OneHot a la primera columna
if cat_cols:
    first_cat_idx = X_df.columns.get_loc(cat_cols[0])
    ct = ColumnTransformer(
        [('one_hot_encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), [first_cat_idx])],
        remainder='passthrough'
    )
    X = ct.fit_transform(X_df)
    print(f"\nOneHotEncoder aplicado a columna '{cat_cols[0]}'")
    print(f"Nuevas dimensiones de X: {X.shape}")
else:
    X = X_df.values

# Codificar variable dependiente y (si es categórica)
if y.dtype == object or str(y.dtype).startswith('category'):
    le_y = preprocessing.LabelEncoder()
    y = le_y.fit_transform(y.astype(str))
    print(f"Variable dependiente codificada: {list(le_y.classes_)}")

# 6. Dividir en conjunto de entrenamiento y prueba (70/30)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

print(f"\nDivisión train/test completada:")
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

# 7. Escalado de variables (estandarización)
sc_X = StandardScaler()
X_train = sc_X.fit_transform(X_train)
X_test = sc_X.transform(X_test)

print(f"\nEscalado completado.")
print(f"Primeros 5 registros de X_train escalados:")
print(X_train[:5])

# Salida esperada: tabla con los primeros 5 registros procesados
print("\n" + "="*60)
print("RESULTADOS FINALES:")
print("="*60)
print(f"Shape de X_train: {X_train.shape}")
print(f"Shape de X_test: {X_test.shape}")
print(f"Shape de y_train: {y_train.shape}")
print(f"Shape de y_test: {y_test.shape}")
print("\nPrimeros 5 registros procesados (X_train):")
print(pd.DataFrame(X_train[:5]))
