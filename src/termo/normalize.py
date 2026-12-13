"""Normalização de palavras: NFD -> remover diacríticos -> minúsculas.

O 'ç' decompõe-se em NFD como 'c' + cedilha combinante, por isso passa a 'c'.
"""
import unicodedata


def normalize(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word.strip())
    sem_acentos = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return sem_acentos.lower()
