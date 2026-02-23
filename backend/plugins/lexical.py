import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List

class LexicalEngine:
    def __init__(self, use_ngrams: bool = False):
        """
        Initializes the TF-IDF vectorizer. 
        If use_ngrams is True, it will use bi-grams and tri-grams to preserve limited word order.
        """
        self.use_ngrams = use_ngrams
        
        ngram_range = (1, 3) if use_ngrams else (1, 1)
        
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=ngram_range,
            lowercase=True
        )
        self.is_fitted = False
        
    def fit(self, corpus: List[str]):
        """Fits the vocabulary to a given corpus of sentences or paragraphs."""
        if not corpus:
            return
        self.vectorizer.fit(corpus)
        self.is_fitted = True
        
    def encode(self, texts: List[str]) -> np.ndarray:
        """Transforms texts into sparse TF-IDF vectors (converted directly to dense for simplicity)."""
        if not self.is_fitted:
            self.fit(texts)
        if not texts:
            return np.array([])
            
        sparse_matrix = self.vectorizer.transform(texts)
        return sparse_matrix.toarray()
