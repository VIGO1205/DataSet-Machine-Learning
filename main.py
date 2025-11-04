"""
Aplicación principal para ejecutar ejercicios de Machine Learning
"""
import streamlit as st
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Agregar carpeta ejercicios al path
sys.path.insert(0, str(Path(__file__).parent / "ejercicios"))

# Configuración de la página
st.set_page_config(page_title="Ejercicios ML", page_icon="📊", layout="wide")

# Título principal
st.title("Ejercicios de Machine Learning")

# Sidebar para seleccionar ejercicio
st.sidebar.header("📚 Menú de Navegación")
ejercicio = st.sidebar.selectbox(
    "Selecciona una opción:",
    ["🏠 Home", "📊 Ejercicio 1", "📈 Ejercicio 2", "🔍 Ejercicio 3"]
)

st.sidebar.markdown("---")
st.sidebar.info("💾 Dataset: Titanic")
st.sidebar.markdown("**👨‍💻 Ejercicios de ML**")

# Mostrar contenido según el ejercicio seleccionado
if ejercicio == "🏠 Home":
    st.header("🏠 Bienvenido a los Ejercicios de Machine Learning")
    
    st.markdown("""
    ### 👋 Introducción
    
    Esta aplicación contiene ejercicios prácticos de Machine Learning enfocados en 
    el preprocesamiento y análisis de datos.
    
    ---
    
    ### 📋 Ejercicios Disponibles:
    
    **📊 Ejercicio 1: Preprocesamiento del Dataset Titanic**
    - Carga y limpieza de datos
    - Tratamiento de valores nulos
    - Codificación de variables categóricas
    - Estandarización de datos
    - División train/test
    
    **📈 Ejercicio 2:** *(En desarrollo)*
    
    **🔍 Ejercicio 3:** *(En desarrollo)*
    
    ---
    
    ### 🚀 Cómo usar:
    
    1. Selecciona un ejercicio del menú lateral
    2. Haz clic en el botón "Ejecutar"
    3. Revisa los resultados
    
    ---
    
    ### 📊 Dataset Utilizado:
    
    **Titanic Dataset** - Información de pasajeros del Titanic
    - 🗂️ Ubicación: `Archive/titanic.csv`
    - 📝 Variables: supervivio, clase, sexo, edad, hermanos_conyuge, padres_hijos, tarifa, embarcacion
    
    """)
    
    # Mostrar algunas métricas
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📁 Ejercicios", "3", delta="Disponibles")
    
    with col2:
        st.metric("✅ Completados", "1", delta="Ejercicio 1")
    
    with col3:
        st.metric("📊 Datasets", "1", delta="Titanic")

elif ejercicio == "📊 Ejercicio 1":
    st.header("📊 Ejercicio 1: Preprocesamiento del Dataset Titanic")
    
    st.markdown("""
    ### 🎯 Objetivo
    Preparar el dataset Titanic para entrenar un modelo de Machine Learning
    
    ### 📝 Pasos del preprocesamiento:
    
    1. ✅ **Cargar dataset** - Lectura del archivo CSV
    2. ✅ **Separar variables** - X (features) e y (target)
    3. ✅ **Imputar valores nulos** - Rellenar datos faltantes con la media
    4. ✅ **Codificar variables categóricas** - Transformar texto a números
    5. ✅ **OneHot Encoding** - Expandir primera variable categórica
    6. ✅ **Dividir datos** - Train (70%) / Test (30%)
    7. ✅ **Estandarizar** - Normalizar valores con StandardScaler
    
    ---
    """)
    
    if st.button("▶️ Ejecutar Ejercicio 1", type="primary"):
        with st.spinner("⏳ Procesando datos..."):
            try:
                import os
                
                # Guardar directorio actual y cambiar a ejercicios
                original_dir = os.getcwd()
                os.chdir("ejercicios")
                
                # Ejecutar el preprocesamiento y capturar variables
                exec_globals = {}
                exec(open("ejercicio01.py").read(), exec_globals)
                
                # Volver al directorio original
                os.chdir(original_dir)
                
                # Extraer las variables generadas
                dataset = exec_globals['dataset']
                X_train = exec_globals['X_train']
                X_test = exec_globals['X_test']
                y_train = exec_globals['y_train']
                y_test = exec_globals['y_test']
                X_df = exec_globals['X_df']
                numeric_cols = exec_globals['numeric_cols']
                cat_cols = exec_globals['cat_cols']
                
                # Mostrar resultados de forma organizada
                st.success("✅ ¡Ejercicio completado exitosamente!")
                
                # Crear tabs para organizar la salida
                tab1, tab2, tab3 = st.tabs(["� Proceso Completo", "📈 Datos Finales", "� Resumen"])
                
                with tab1:
                    st.markdown("### 📊 Proceso de Preprocesamiento Paso a Paso")
                    
                    # Paso 1: Dataset Original
                    st.markdown("#### 1️⃣ Dataset Original Cargado")
                    st.markdown("**Explicación:** Se cargó el archivo CSV con los datos del Titanic.")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Filas", dataset.shape[0])
                    with col2:
                        st.metric("Columnas", dataset.shape[1])
                    
                    with st.expander("👀 Ver primeras 10 filas del dataset"):
                        st.dataframe(dataset.head(10), use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Paso 2: Separación de variables
                    st.markdown("#### 2️⃣ Separación de Variables")
                    st.markdown("**Explicación:** Se separó la variable objetivo (supervivio) de las variables predictoras (features).")
                    st.code(f"Columnas predictoras (X): {list(X_df.columns)}")
                    st.info(f"✅ Variable objetivo (y): supervivio")
                    
                    st.markdown("---")
                    
                    # Paso 3: Imputación
                    st.markdown("#### 3️⃣ Imputación de Valores Nulos")
                    st.markdown("**Explicación:** Los valores faltantes en columnas numéricas se rellenaron con la media de cada columna.")
                    if numeric_cols:
                        st.success(f"✅ Columnas imputadas: {', '.join(numeric_cols)}")
                    else:
                        st.info("No había valores nulos para imputar")
                    
                    st.markdown("---")
                    
                    # Paso 4: Codificación
                    st.markdown("#### 4️⃣ Codificación de Variables Categóricas")
                    st.markdown("**Explicación:** Las variables de texto (sexo, embarcacion) se convirtieron a números usando LabelEncoder.")
                    if cat_cols:
                        for col in cat_cols:
                            st.write(f"• **{col}**: Convertido a valores numéricos")
                    
                    st.markdown("---")
                    
                    # Paso 5: OneHot
                    st.markdown("#### 5️⃣ OneHot Encoding")
                    st.markdown("**Explicación:** La primera variable categórica se expandió en múltiples columnas (una por cada categoría).")
                    if cat_cols:
                        st.info(f"🔥 OneHotEncoder aplicado a: **{cat_cols[0]}**")
                    
                    st.markdown("---")
                    
                    # Paso 6: División
                    st.markdown("#### 6️⃣ División Train/Test")
                    st.markdown("**Explicación:** Los datos se dividieron en 70% entrenamiento y 30% prueba.")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("🎓 Train", "70%", delta=f"{X_train.shape[0]} registros")
                    with col2:
                        st.metric("🧪 Test", "30%", delta=f"{X_test.shape[0]} registros")
                    
                    st.markdown("---")
                    
                    # Paso 7: Escalado
                    st.markdown("#### 7️⃣ Estandarización (StandardScaler)")
                    st.markdown("**Explicación:** Todos los valores se normalizaron para tener media 0 y desviación estándar 1.")
                    st.success("✅ Estandarización aplicada con StandardScaler")
                
                with tab2:
                    st.markdown("### 📈 Datos Finales Procesados")
                    
                    st.markdown("#### 🎓 Datos de Entrenamiento (X_train)")
                    st.markdown("Primeros 5 registros escalados y listos para entrenar:")
                    df_train = pd.DataFrame(
                        X_train[:5],
                        columns=[f"Feature_{i+1}" for i in range(X_train.shape[1])]
                    )
                    st.dataframe(df_train, use_container_width=True)
                    
                    st.markdown("#### 🧪 Datos de Prueba (X_test)")
                    st.markdown("Primeros 5 registros escalados y listos para validar:")
                    df_test = pd.DataFrame(
                        X_test[:5],
                        columns=[f"Feature_{i+1}" for i in range(X_test.shape[1])]
                    )
                    st.dataframe(df_test, use_container_width=True)
                    
                    st.markdown("#### 🎯 Variable Objetivo (y_train)")
                    st.code(f"Primeros 10 valores: {y_train[:10]}")
                
                with tab3:
                    st.markdown("### 📋 Resumen General")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 🎓 Conjunto de Entrenamiento")
                        st.metric("X_train shape", f"{X_train.shape}")
                        st.metric("y_train shape", f"{y_train.shape}")
                    
                    with col2:
                        st.markdown("#### 🧪 Conjunto de Prueba")
                        st.metric("X_test shape", f"{X_test.shape}")
                        st.metric("y_test shape", f"{y_test.shape}")
                    
                    st.markdown("---")
                    
                    st.markdown("### ✨ Estado del Preprocesamiento")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("📊 Features", X_train.shape[1])
                    
                    with col2:
                        st.metric("✅ Train/Test", "70/30")
                    
                    with col3:
                        st.metric("🔧 Pasos", "7")
                    
                    st.success("🎉 Los datos están completamente preprocesados y listos para entrenar un modelo de Machine Learning")
                
            except Exception as e:
                os.chdir(original_dir)
                st.error(f"❌ Error al ejecutar: {e}")
                st.exception(e)

elif ejercicio == "📈 Ejercicio 2":
    st.header("📈 Ejercicio 2: Student Performance Dataset")
    
    st.markdown("""
    ### 🎯 Objetivo
    Procesar los datos para predecir la nota final (G3) de los estudiantes
    
    ### 📝 Pasos del preprocesamiento:
    
    1. ✅ **Cargar dataset** - Datos de rendimiento estudiantil
    2. ✅ **Eliminar duplicados** - Limpiar datos repetidos
    3. ✅ **Verificar inconsistencias** - Validar rangos de notas (0-20)
    4. ✅ **Separar variables** - X (features) e y (G3)
    5. ✅ **OneHot Encoding** - Codificar todas las variables categóricas
    6. ✅ **Normalizar** - Escalar age, absences, G1, G2 (0-1)
    7. ✅ **Dividir datos** - Train (80%) / Test (20%)
    8. 🎁 **Reto adicional** - Correlación entre G1, G2 y G3
    
    ---
    """)
    
    if st.button("▶️ Ejecutar Ejercicio 2", type="primary"):
        with st.spinner("⏳ Procesando datos de estudiantes..."):
            try:
                import os
                
                # Guardar directorio actual y cambiar a ejercicios
                original_dir = os.getcwd()
                os.chdir("ejercicios")
                
                # Ejecutar el preprocesamiento y capturar variables
                exec_globals = {}
                exec(open("ejercicio02.py").read(), exec_globals)
                
                # Volver al directorio original
                os.chdir(original_dir)
                
                # Extraer las variables generadas
                dataset = exec_globals['dataset']
                X_train = exec_globals['X_train']
                X_test = exec_globals['X_test']
                y_train = exec_globals['y_train']
                y_test = exec_globals['y_test']
                X_encoded = exec_globals['X_encoded']
                correlation_data = exec_globals['correlation_data']
                categorical_cols = exec_globals['categorical_cols']
                
                # Mostrar resultados de forma organizada
                st.success("✅ ¡Ejercicio 2 completado exitosamente!")
                
                # Crear tabs para organizar la salida
                tab1, tab2, tab3, tab4 = st.tabs(["📊 Proceso Completo", "📈 Correlaciones", "📋 Datos Finales", "📉 Resumen"])
                
                with tab1:
                    st.markdown("### 📊 Proceso de Preprocesamiento Paso a Paso")
                    
                    # Paso 1: Dataset Original
                    st.markdown("#### 1️⃣ Dataset Original Cargado")
                    st.markdown("**Explicación:** Se cargó el dataset de rendimiento estudiantil (Student Performance).")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Estudiantes", dataset.shape[0])
                    with col2:
                        st.metric("Variables", dataset.shape[1])
                    
                    with st.expander("👀 Ver primeras 10 filas del dataset"):
                        st.dataframe(dataset.head(10), use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Paso 2: Limpieza
                    st.markdown("#### 2️⃣ Eliminación de Duplicados y Validación")
                    st.markdown("**Explicación:** Se eliminaron filas duplicadas y se validaron los rangos de las notas (0-20).")
                    st.success(f"✅ Dataset limpio con {dataset.shape[0]} registros válidos")
                    
                    st.markdown("---")
                    
                    # Paso 3: Variables categóricas
                    st.markdown("#### 3️⃣ OneHot Encoding")
                    st.markdown("**Explicación:** Todas las variables categóricas se expandieron en columnas binarias (0/1).")
                    st.info(f"🔥 Variables codificadas: {', '.join(categorical_cols)}")
                    st.metric("Columnas después de OneHot", X_encoded.shape[1])
                    
                    st.markdown("---")
                    
                    # Paso 4: Normalización
                    st.markdown("#### 4️⃣ Normalización (MinMaxScaler)")
                    st.markdown("**Explicación:** Las variables numéricas se escalaron al rango 0-1 para mejorar el rendimiento del modelo.")
                    st.success("✅ Variables normalizadas: age, absences, G1, G2")
                    
                    st.markdown("---")
                    
                    # Paso 5: División
                    st.markdown("#### 5️⃣ División Train/Test")
                    st.markdown("**Explicación:** Los datos se dividieron en 80% entrenamiento y 20% prueba.")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("🎓 Train", "80%", delta=f"{X_train.shape[0]} estudiantes")
                    with col2:
                        st.metric("🧪 Test", "20%", delta=f"{X_test.shape[0]} estudiantes")
                
                with tab2:
                    st.markdown("### 📈 Análisis de Correlación entre Notas")
                    st.markdown("**Reto Adicional:** Análisis de correlación entre G1 (1er periodo), G2 (2do periodo) y G3 (nota final)")
                    
                    # Mostrar matriz de correlación
                    st.dataframe(correlation_data.style.background_gradient(cmap='RdYlGn', vmin=-1, vmax=1), use_container_width=True)
                    
                    st.markdown("#### 📊 Interpretación:")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        corr_g1_g3 = correlation_data.loc['G1', 'G3']
                        st.metric("G1 ↔ G3", f"{corr_g1_g3:.3f}")
                        if corr_g1_g3 > 0.7:
                            st.success("Correlación fuerte ✅")
                        else:
                            st.warning("Correlación moderada ⚠️")
                    
                    with col2:
                        corr_g2_g3 = correlation_data.loc['G2', 'G3']
                        st.metric("G2 ↔ G3", f"{corr_g2_g3:.3f}")
                        if corr_g2_g3 > 0.8:
                            st.success("Correlación muy fuerte ✅")
                        else:
                            st.warning("Correlación moderada ⚠️")
                    
                    with col3:
                        corr_g1_g2 = correlation_data.loc['G1', 'G2']
                        st.metric("G1 ↔ G2", f"{corr_g1_g2:.3f}")
                        if corr_g1_g2 > 0.7:
                            st.success("Correlación fuerte ✅")
                        else:
                            st.info("Correlación moderada ℹ️")
                    
                    st.markdown("---")
                    st.info("💡 **Conclusión:** Las notas de periodos anteriores (G1, G2) son buenos predictores de la nota final (G3)")
                
                with tab3:
                    st.markdown("### 📋 Datos Finales Procesados")
                    
                    st.markdown("#### 🎓 Datos de Entrenamiento (X_train)")
                    st.markdown("Primeros 5 estudiantes (normalizados y codificados):")
                    df_train = pd.DataFrame(
                        X_train[:5],
                        columns=[f"Feature_{i+1}" for i in range(X_train.shape[1])]
                    )
                    st.dataframe(df_train, use_container_width=True)
                    
                    st.markdown("#### 🧪 Datos de Prueba (X_test)")
                    st.markdown("Primeros 5 estudiantes:")
                    df_test = pd.DataFrame(
                        X_test[:5],
                        columns=[f"Feature_{i+1}" for i in range(X_test.shape[1])]
                    )
                    st.dataframe(df_test, use_container_width=True)
                    
                    st.markdown("#### 🎯 Notas Finales (y_train)")
                    st.code(f"Primeras 10 notas G3: {y_train[:10]}")
                
                with tab4:
                    st.markdown("### 📉 Resumen General")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 🎓 Conjunto de Entrenamiento")
                        st.metric("X_train shape", f"{X_train.shape}")
                        st.metric("y_train shape", f"{y_train.shape}")
                    
                    with col2:
                        st.markdown("#### 🧪 Conjunto de Prueba")
                        st.metric("X_test shape", f"{X_test.shape}")
                        st.metric("y_test shape", f"{y_test.shape}")
                    
                    st.markdown("---")
                    
                    st.markdown("### ✨ Estado del Preprocesamiento")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("📊 Features", X_train.shape[1])
                    
                    with col2:
                        st.metric("✅ Train/Test", "80/20")
                    
                    with col3:
                        st.metric("🔧 Pasos", "8")
                    
                    with col4:
                        st.metric("📚 Estudiantes", dataset.shape[0])
                    
                    st.success("🎉 Los datos están listos para entrenar un modelo que prediga la nota final (G3)")
                
            except Exception as e:
                os.chdir(original_dir)
                st.error(f"❌ Error al ejecutar: {e}")
                st.exception(e)

elif ejercicio == "🔍 Ejercicio 3":
    st.header("🔍 Ejercicio 3: Iris Dataset")
    
    st.markdown("""
    ### 🎯 Objetivo
    Implementar un flujo completo de preprocesamiento y visualizar resultados del dataset Iris
    
    ### 📝 Pasos del preprocesamiento:
    
    1. ✅ **Cargar dataset** - Desde sklearn.datasets (load_iris)
    2. ✅ **Convertir a DataFrame** - Agregar nombres de columnas
    3. ✅ **Estandarizar** - StandardScaler (media=0, std=1)
    4. ✅ **Dividir datos** - Train (70%) / Test (30%)
    5. ✅ **Visualizar** - Gráfico de dispersión por clase
    6. 📊 **Estadísticas** - Descriptivas del dataset estandarizado
    
    ---
    """)
    
    if st.button("▶️ Ejecutar Ejercicio 3", type="primary"):
        with st.spinner("⏳ Procesando dataset Iris..."):
            try:
                import os
                from pathlib import Path
                
                # Guardar directorio actual y cambiar a ejercicios
                original_dir = os.getcwd()
                os.chdir("ejercicios")
                
                # Ejecutar el preprocesamiento y capturar variables
                exec_globals = {}
                exec(open("ejercicio03.py").read(), exec_globals)
                
                # Volver al directorio original
                os.chdir(original_dir)
                
                # Extraer las variables generadas
                iris = exec_globals['iris']
                df = exec_globals['df']
                df_scaled = exec_globals['df_scaled']
                X_train = exec_globals['X_train']
                X_test = exec_globals['X_test']
                y_train = exec_globals['y_train']
                y_test = exec_globals['y_test']
                stats = exec_globals['stats']
                correlation = exec_globals['correlation']
                
                # Mostrar resultados de forma organizada
                st.success("✅ ¡Ejercicio 3 completado exitosamente!")
                
                # Crear tabs para organizar la salida
                tab1, tab2, tab3, tab4 = st.tabs(["📊 Proceso Completo", "📈 Visualización", "📋 Estadísticas", "🎯 Resumen"])
                
                with tab1:
                    st.markdown("### 📊 Proceso de Preprocesamiento Paso a Paso")
                    
                    # Paso 1: Dataset Original
                    st.markdown("#### 1️⃣ Dataset Iris Cargado")
                    st.markdown("**Explicación:** Se cargó el famoso dataset Iris desde sklearn, con 3 especies de flores.")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("🌸 Muestras", iris.data.shape[0])
                    with col2:
                        st.metric("📊 Características", iris.data.shape[1])
                    with col3:
                        st.metric("🏷️ Clases", len(iris.target_names))
                    
                    st.info(f"🌺 Especies: {', '.join(iris.target_names)}")
                    
                    with st.expander("👀 Ver primeras 10 filas del dataset"):
                        st.dataframe(df.head(10), use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Paso 2: Distribución de clases
                    st.markdown("#### 2️⃣ Distribución de Clases")
                    st.markdown("**Explicación:** Cada especie tiene el mismo número de muestras (dataset balanceado).")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("🌸 Setosa", (df['species'] == 'setosa').sum())
                    with col2:
                        st.metric("🌺 Versicolor", (df['species'] == 'versicolor').sum())
                    with col3:
                        st.metric("🌼 Virginica", (df['species'] == 'virginica').sum())
                    
                    st.markdown("---")
                    
                    # Paso 3: Estandarización
                    st.markdown("#### 3️⃣ Estandarización (StandardScaler)")
                    st.markdown("**Explicación:** Los datos se estandarizaron para tener media 0 y desviación estándar 1.")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Media promedio", "~0.00", help="Después de estandarizar")
                    with col2:
                        st.metric("Desviación estándar", "~1.00", help="Después de estandarizar")
                    
                    st.success("✅ Todas las características estandarizadas correctamente")
                    
                    st.markdown("---")
                    
                    # Paso 4: División
                    st.markdown("#### 4️⃣ División Train/Test")
                    st.markdown("**Explicación:** Los datos se dividieron en 70% entrenamiento y 30% prueba.")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("🎓 Train", "70%", delta=f"{X_train.shape[0]} muestras")
                    with col2:
                        st.metric("🧪 Test", "30%", delta=f"{X_test.shape[0]} muestras")
                
                with tab2:
                    st.markdown("### 📈 Visualización: Sepal Length vs Petal Length")
                    st.markdown("**Explicación:** Gráfico de dispersión mostrando cómo se distribuyen las especies según dos características.")
                    
                    # Mostrar el gráfico generado
                    img_path = Path("Archive/iris_scatter.png")
                    if img_path.exists():
                        st.image(str(img_path), use_container_width=True, caption="Distribución de especies por características estandarizadas")
                    else:
                        st.warning("⚠️ Gráfico no encontrado")
                    
                    st.markdown("---")
                    
                    st.markdown("#### 🔍 Interpretación del Gráfico:")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown("**🌸 Setosa (Rojo)**")
                        st.write("• Fácilmente separable")
                        st.write("• Valores bajos en ambas características")
                    
                    with col2:
                        st.markdown("**🌺 Versicolor (Verde)**")
                        st.write("• En la región media")
                        st.write("• Algunos solapamientos con virginica")
                    
                    with col3:
                        st.markdown("**🌼 Virginica (Azul)**")
                        st.write("• Valores más altos")
                        st.write("• Pétalos más largos")
                    
                    st.info("💡 **Conclusión:** Las especies tienen patrones distinguibles, especialmente setosa está claramente separada.")
                    
                    st.markdown("---")
                    
                    # Análisis de correlación
                    st.markdown("#### 🔗 Correlación entre Características")
                    st.dataframe(correlation.style.background_gradient(cmap='coolwarm', vmin=-1, vmax=1), use_container_width=True)
                
                with tab3:
                    st.markdown("### 📋 Estadísticas Descriptivas (Datos Estandarizados)")
                    
                    st.markdown("**Explicación:** Resumen estadístico de todas las características después de la estandarización.")
                    st.dataframe(stats.style.background_gradient(cmap='YlOrRd'), use_container_width=True)
                    
                    st.markdown("---")
                    
                    st.markdown("#### 📊 Datos Finales de Entrenamiento")
                    st.markdown("Primeros 5 registros de X_train (estandarizados):")
                    df_train = pd.DataFrame(
                        X_train[:5],
                        columns=iris.feature_names
                    )
                    st.dataframe(df_train, use_container_width=True)
                    
                    st.markdown("#### 🎯 Clases Correspondientes (y_train)")
                    species_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
                    y_train_species = [species_map[i] for i in y_train[:5]]
                    st.code(f"Primeras 5 clases: {y_train_species}")
                
                with tab4:
                    st.markdown("### 🎯 Resumen General")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 🎓 Conjunto de Entrenamiento")
                        st.metric("X_train shape", f"{X_train.shape}")
                        st.metric("y_train shape", f"{y_train.shape}")
                    
                    with col2:
                        st.markdown("#### 🧪 Conjunto de Prueba")
                        st.metric("X_test shape", f"{X_test.shape}")
                        st.metric("y_test shape", f"{y_test.shape}")
                    
                    st.markdown("---")
                    
                    st.markdown("### ✨ Estado del Preprocesamiento")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("🌸 Muestras", iris.data.shape[0])
                    
                    with col2:
                        st.metric("📊 Features", iris.data.shape[1])
                    
                    with col3:
                        st.metric("✅ Train/Test", "70/30")
                    
                    with col4:
                        st.metric("🏷️ Clases", 3)
                    
                    st.markdown("---")
                    
                    st.markdown("### 🌺 Características del Dataset Iris:")
                    
                    features_info = pd.DataFrame({
                        'Característica': iris.feature_names,
                        'Descripción': [
                            'Longitud del sépalo (cm)',
                            'Ancho del sépalo (cm)',
                            'Longitud del pétalo (cm)',
                            'Ancho del pétalo (cm)'
                        ]
                    })
                    st.dataframe(features_info, use_container_width=True, hide_index=True)
                    
                    st.success("🎉 Dataset Iris completamente preprocesado y visualizado. Listo para entrenar modelos de clasificación!")
                
            except Exception as e:
                os.chdir(original_dir)
                st.error(f"❌ Error al ejecutar: {e}")
                st.exception(e)
