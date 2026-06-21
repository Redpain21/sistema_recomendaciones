from utils import load_movies


# ==========================
# 1. Cargar datos
# ==========================

df = load_movies()

print("Dataset cargado correctamente")
print(df.head())


# ==========================
# 2. Exploración inicial
# ==========================

print("\nDimensiones del dataset:")
print(df.shape)


print("\nColumnas disponibles:")
print(df.columns)


# ==========================
# 3. Recomendador simple
# ==========================

# Media global de calificaciones
C = df['vote_average'].mean()

print("\nCalificación promedio global:")
print(C)


# Número mínimo de votos para entrar al ranking
m = df['vote_count'].quantile(0.90)

print("\nNúmero mínimo de votos:")
print(m)

# ==========================
# 4. Filtrar películas calificadas
# ==========================

q_movies = df.copy().loc[df['vote_count'] >= m]

print("\nPelículas después del filtro:")
print(q_movies.shape)


# ==========================
# 5. Fórmula Weighted Rating
# ==========================

def weighted_rating(x, m=m, C=C):
    v = x['vote_count']
    R = x['vote_average']

    return (v/(v+m) * R) + (m/(m+v) * C)


# Crear puntuación
q_movies['score'] = q_movies.apply(weighted_rating, axis=1)


# Ordenar resultados
q_movies = q_movies.sort_values(
    'score',
    ascending=False
)


# ==========================
# 6. Mostrar recomendaciones
# ==========================

print("\nTop 15 películas recomendadas:")
print(
    q_movies[['title',
              'vote_count',
              'vote_average',
              'score']]
    .head(15)
)

# Guardar ranking generado

q_movies[['title',
          'vote_count',
          'vote_average',
          'score']].head(250).to_csv(
    "output/top_250_recomendadas.csv",
    index=False
)

print("\nArchivo generado correctamente en output/")

import matplotlib.pyplot as plt


top10 = q_movies.head(10)


plt.figure(figsize=(10,5))

plt.barh(
    top10['title'],
    top10['score']
)

plt.xlabel("Puntuación")
plt.ylabel("Película")
plt.title("Top 10 películas recomendadas")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "output/top10_peliculas.png"
)

plt.show()