from utils import load_movies

from ast import literal_eval

import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.metrics.pairwise import cosine_similarity


# ==========================
# 1. Cargar datos
# ==========================

df = load_movies()

keywords = pd.read_csv("./data/keywords.csv")


print("Dataset cargado")
print(df[['title','overview']].head())


print("\nKeywords cargadas")
print(keywords.head())


# ==========================
# 2. Preparar IDs
# ==========================

df['id'] = df['id'].astype(str)

keywords['id'] = keywords['id'].astype(str)



# ==========================
# 3. Unir keywords
# ==========================

df = df.merge(
    keywords[['id','keywords']],
    on='id',
    how='left'
)


print("\nDatos unidos correctamente")

print(df[['title','keywords']].head())



# ==========================
# 4. Limpiar texto
# ==========================

df['overview'] = df['overview'].fillna('')

df['keywords'] = df['keywords'].fillna('[]')



# Convertir keywords texto a lista

df['keywords'] = df['keywords'].apply(
    literal_eval
)



# Sacar nombres de keywords

def get_keywords(x):

    palabras = []

    for item in x:
        palabras.append(
            item['name']
        )

    return palabras



df['keywords'] = df['keywords'].apply(
    get_keywords
)


print("\nKeywords limpias")

print(df[['title','keywords']].head())



# ==========================
# 5. Crear Metadata Soup
# ==========================


def create_soup(x):

    keywords = " ".join(x['keywords'])

    return (
        x['overview']
        + " "
        + keywords
    )



df['soup'] = df.apply(
    create_soup,
    axis=1
)



print("\nMetadata Soup creada")

print(df[['title','soup']].head())



# ==========================
# 6. CountVectorizer
# ==========================


count = CountVectorizer(
    stop_words='english'
)


count_matrix = count.fit_transform(
    df['soup']
)


print("\nMatriz creada")

print(count_matrix.shape)



# ==========================
# 7. Similitud Coseno
# ==========================


cosine_sim = cosine_similarity(
    count_matrix,
    count_matrix
)


print("\nSimilitud creada")

print(cosine_sim.shape)



# ==========================
# 8. Índices
# ==========================


df = df.reset_index()


indices = pd.Series(
    df.index,
    index=df['title']
).drop_duplicates()



# ==========================
# 9. Recomendador
# ==========================


def get_recommendations(title):

    idx = indices[title]


    scores = list(
        enumerate(cosine_sim[idx])
    )


    scores = sorted(
        scores,
        key=lambda x:x[1],
        reverse=True
    )


    scores = scores[1:11]


    movie_indices = [
        i[0] for i in scores
    ]


    return df['title'].iloc[movie_indices]



# ==========================
# 10. Prueba
# ==========================


print("\nPelículas recomendadas:")


print(
    get_recommendations(
        "The Dark Knight Rises"
    )
)