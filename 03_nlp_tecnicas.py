from utils import load_movies

import pandas as pd


# ==========================
# 1. Cargar datos
# ==========================

df = load_movies()


print("Dataset cargado")

print(df[['title','overview']].head())


# ==========================
# 2. Preparar texto
# ==========================

df['overview'] = df['overview'].fillna('')


print("\nEjemplo de texto:")

print(df['overview'].iloc[0])


# ==========================
# 3. Preparar NLTK
# ==========================

import nltk

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')


print("\nNLTK listo")


# ==========================
# 4. Tokenización
# ==========================

from nltk.tokenize import word_tokenize


texto = df['overview'].iloc[0]


tokens = word_tokenize(texto)


print("\nTexto original:")
print(texto)


print("\nTokens:")
print(tokens[:20])


# ==========================
# 5. Eliminación de Stopwords
# ==========================

from nltk.corpus import stopwords


stop_words = set(
    stopwords.words('english')
)


filtered_tokens = [
    word for word in tokens
    if word.lower() not in stop_words
]


print("\nTokens sin stopwords:")
print(filtered_tokens[:20])


# ==========================
# 6. Stemming
# ==========================

from nltk.stem import PorterStemmer


stemmer = PorterStemmer()


stemmed_words = [
    stemmer.stem(word)
    for word in filtered_tokens
]


print("\nPalabras con stemming:")
print(stemmed_words[:20])


# ==========================
# 7. Lematización
# ==========================

from nltk.stem import WordNetLemmatizer


lemmatizer = WordNetLemmatizer()


lemmatized_words = [
    lemmatizer.lemmatize(word)
    for word in filtered_tokens
]


print("\nPalabras con lematización:")
print(lemmatized_words[:20])


# ==========================
# 8. Bag of Words
# ==========================

from sklearn.feature_extraction.text import CountVectorizer


count = CountVectorizer(
    stop_words='english'
)


bow_matrix = count.fit_transform(
    df['overview']
)


print("\nMatriz Bag of Words:")
print(bow_matrix.shape)



# ==========================
# 9. TF-IDF
# ==========================

from sklearn.feature_extraction.text import TfidfVectorizer


tfidf = TfidfVectorizer(
    stop_words='english'
)


tfidf_matrix = tfidf.fit_transform(
    df['overview']
)


print("\nMatriz TF-IDF:")
print(tfidf_matrix.shape)



# ==========================
# 10. WordCloud
# ==========================

from wordcloud import WordCloud
import matplotlib.pyplot as plt


# Unir todas las sinopsis

all_text = " ".join(
    df['overview']
)


# Crear nube de palabras

wordcloud = WordCloud(
    width=800,
    height=400,
    background_color='white'
).generate(all_text)



# Guardar imagen

plt.figure(figsize=(12,6))


plt.imshow(
    wordcloud,
    interpolation='bilinear'
)


plt.axis("off")


plt.title(
    "Palabras más frecuentes en películas"
)


plt.savefig(
    "./output/wordcloud.png",
    bbox_inches="tight"
)


plt.close()


print("\nWordCloud generado correctamente")
print("Archivo guardado en output/wordcloud.png")