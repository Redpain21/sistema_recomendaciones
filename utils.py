import pandas as pd


def load_movies(path="data/movies_metadata.csv"):
    """
    Carga el dataset principal de películas
    """
    df = pd.read_csv(path, low_memory=False)
    return df