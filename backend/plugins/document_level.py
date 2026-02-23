from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from nltk.tokenize import word_tokenize
import numpy as np
from typing import List

class Doc2VecEngine:
    def __init__(self, vector_size: int = 50, min_count: int = 1, epochs: int = 20):
        """
        Doc2Vec embedding engine for Document level comprehension.
        Since Doc2Vec requires training, it trains a small local model on the uploaded texts on the fly.
        """
        self.vector_size = vector_size
        self.min_count = min_count
        self.epochs = epochs
        self.model = None

    def fit(self, texts: List[str]):
        """Fits Doc2Vec on the specific documents being compared."""
        if not texts:
            return

        tagged_data = [
            TaggedDocument(words=word_tokenize(t.lower()), tags=[str(i)]) 
            for i, t in enumerate(texts)
        ]

        self.model = Doc2Vec(
            vector_size=self.vector_size, 
            min_count=self.min_count, 
            epochs=self.epochs
        )
        self.model.build_vocab(tagged_data)
        self.model.train(tagged_data, total_examples=self.model.corpus_count, epochs=self.model.epochs)

    def encode(self, texts: List[str]) -> np.ndarray:
        """Infers dense Doc2Vec embeddings for given texts."""
        if not self.model:
            self.fit(texts)
        if not texts:
            return np.array([])
            
        vectors = []
        for t in texts:
            tokenized = word_tokenize(t.lower())
            vector = self.model.infer_vector(tokenized)
            vectors.append(vector)
            
        return np.array(vectors)
