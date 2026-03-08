# ============================================================
# PROYECTO FINAL - MINERÍA DE DATOS
# Análisis y segmentación de películas usando TMDB + Clustering
# Dashboard interactivo con Streamlit
# ============================================================

# ============================================================
# 1. LIBRERÍAS
# ============================================================

# Streamlit → crear el dashboard web
import streamlit as st

# Pandas → manipulación de datos
import pandas as pd

# Numpy → operaciones numéricas
import numpy as np

# Requests → realizar consultas a la API
import requests

# Plotly → gráficos interactivos
import plotly.express as px

# Librerías de Machine Learning
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ============================================================
# 2. CONFIGURACIÓN GENERAL
# ============================================================

st.set_page_config(
    page_title="TMDB - Análisis de Películas",
    layout="wide"
)

st.title("🎬 Análisis y Segmentación de Películas usando TMDB")

st.write("""
Este dashboard analiza películas obtenidas desde la **API de TMDB (The Movie Database)**.
El objetivo es explorar tendencias del cine y aplicar **clustering (K-Means)** para
agrupar películas según características como rating, votos y popularidad.
""")

# ============================================================
# 3. CONFIGURACIÓN DE LA API
# ============================================================

# IMPORTANTE:
# Crear cuenta en https://www.themoviedb.org
# Luego obtener API Key en:
# Settings → API

API_KEY = "5e1afa3c0b75fdc9c1fc192c554f435e"

BASE_URL = "https://api.themoviedb.org/3/movie/popular"

# ============================================================
# 4. FUNCIÓN PARA DESCARGAR DATOS DESDE TMDB
# ============================================================

@st.cache_data
def obtener_peliculas(api_key, paginas=25):
    """
    Esta función consulta la API de TMDB para obtener películas populares.

    Cada página devuelve aproximadamente 20 películas.
    Si consultamos 25 páginas → tendremos ~500 películas.

    Se usa un loop para recorrer varias páginas de la API.
    """

    peliculas = []

    for page in range(1, paginas + 1):

        url = f"{BASE_URL}?api_key={api_key}&language=en-US&page={page}"

        try:
            response = requests.get(url)

            # Verificamos si la consulta fue exitosa
            if response.status_code != 200:
                st.warning(f"Error en página {page}")
                continue

            data = response.json()

            # Extraemos las películas de la respuesta
            for movie in data["results"]:

                peliculas.append({
                    "title": movie["title"],
                    "release_date": movie["release_date"],
                    "rating": movie["vote_average"],
                    "votes": movie["vote_count"],
                    "popularity": movie["popularity"],
                    "language": movie["original_language"]
                })

        except Exception as e:
            st.error(f"Error consultando API: {e}")

    df = pd.DataFrame(peliculas)

    return df


# ============================================================
# 5. DESCARGA DE DATOS
# ============================================================

st.sidebar.header("⚙️ Configuración")

num_pages = st.sidebar.slider(
    "Cantidad de páginas a consultar",
    5,
    30,
    25
)

with st.spinner("Descargando datos desde TMDB..."):
    df = obtener_peliculas(API_KEY, num_pages)

# ============================================================
# 6. LIMPIEZA Y PREPARACIÓN DE DATOS
# ============================================================

# Convertimos fecha a datetime
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")

# Extraemos el año
df["year"] = df["release_date"].dt.year

# Eliminamos filas sin datos importantes
df = df.dropna(subset=["rating", "votes", "popularity"])

# Creamos variable década (feature engineering)
df["decade"] = (df["year"] // 10) * 10

# ============================================================
# 7. FILTROS INTERACTIVOS
# ============================================================

st.sidebar.header("Filtros")

year_min = int(df["year"].min())
year_max = int(df["year"].max())

year_range = st.sidebar.slider(
    "Rango de años",
    year_min,
    year_max,
    (year_min, year_max)
)

languages = sorted(df["language"].unique())

selected_languages = st.sidebar.multiselect(
    "Idioma original",
    languages
)

# Aplicamos filtros
df_filtered = df[(df["year"] >= year_range[0]) &
                 (df["year"] <= year_range[1])]

if selected_languages:
    df_filtered = df_filtered[df_filtered["language"].isin(selected_languages)]

# ============================================================
# 8. ANÁLISIS EXPLORATORIO
# ============================================================

st.header("📊 Exploración del dataset")

col1, col2, col3 = st.columns(3)

col1.metric("Películas analizadas", len(df_filtered))
col2.metric("Rating promedio", round(df_filtered["rating"].mean(), 2))
col3.metric("Promedio de votos", int(df_filtered["votes"].mean()))

st.subheader("Primeras filas del dataset")

st.dataframe(df_filtered.head(20))

# ============================================================
# 9. VISUALIZACIONES
# ============================================================

st.header("📈 Visualizaciones")

# Distribución de ratings
st.subheader("Distribución de ratings")

fig_hist = px.histogram(
    df_filtered,
    x="rating",
    nbins=30,
    title="Distribución de ratings"
)

st.plotly_chart(fig_hist, key="hist_ratings")

# Películas por año
st.subheader("Cantidad de películas por año")

movies_year = df_filtered.groupby("year").size().reset_index(name="count")

fig_year = px.line(
    movies_year,
    x="year",
    y="count",
    markers=True,
    title="Producción de películas por año"
)

st.plotly_chart(fig_year, key="movies_by_year")

# Relación votos vs rating
st.subheader("Relación entre rating y votos")

fig_scatter = px.scatter(
    df_filtered,
    x="votes",
    y="rating",
    size="popularity",
    hover_data=["title"],
    title="Relación votos vs rating"
)

st.plotly_chart(fig_scatter, key="votes_vs_rating")

# ============================================================
# 10. TÉCNICA DE MINERÍA DE DATOS: CLUSTERING
# ============================================================

st.header("🤖 Segmentación de películas (Clustering)")

st.write("""
Se aplica el algoritmo **K-Means** para agrupar películas según:

- rating
- cantidad de votos
- popularidad

El objetivo es identificar **tipos de películas similares**.
""")

# Seleccionamos variables para clustering
features = df_filtered[["rating", "votes", "popularity"]]

# Escalamos variables
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# Modelo KMeans
kmeans = KMeans(n_clusters=3, random_state=42)

df_filtered["cluster"] = kmeans.fit_predict(scaled_data)

# ============================================================
# 11. VISUALIZACIÓN DE CLUSTERS
# ============================================================

st.subheader("Clusters detectados")

fig_cluster = px.scatter(
    df_filtered,
    x="rating",
    y="votes",
    color="cluster",
    hover_data=["title"],
    title="Segmentación de películas"
)

st.plotly_chart(fig_cluster, key="clusters_chart")


# ============================================================
# 12. INTERPRETACIÓN DE RESULTADOS
# ============================================================

st.header("📌 Hallazgos")

cluster_counts = df_filtered["cluster"].value_counts()

st.write("Cantidad de películas por cluster:")

st.write(cluster_counts)

st.markdown("""
### Interpretación posible

- **Cluster 0**: películas con muchos votos y alta popularidad  
- **Cluster 1**: películas con popularidad media  
- **Cluster 2**: películas con menor visibilidad  

Esto permite identificar **diferentes perfiles de películas dentro del dataset**.
""")

# ============================================================
# 13. CONSIDERACIONES ÉTICAS
# ============================================================

st.header("⚖️ Consideraciones éticas")

st.write("""
Los datos utilizados provienen de la API pública de **TMDB (The Movie Database)**.
No contienen información personal identificable.

Sin embargo, es importante considerar posibles **sesgos en los ratings**, ya que
las plataformas de cine suelen reflejar preferencias culturales y una mayor
participación de ciertos países o grupos de usuarios.

Por lo tanto, los resultados deben interpretarse como tendencias generales
y no como evaluaciones absolutas de calidad cinematográfica.
""")