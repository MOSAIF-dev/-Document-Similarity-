import numpy as np
import spacy
from typing import List

class SpacySemanticEngine:
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Uses spaCy's built-in word vectors to act as our Word2Vec/GloVe shallow semantic stand-in
        for the MVP to avoid massive gensim model downloads.
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"Model {model_name} not found. Please run: python -m spacy download {model_name}")
            raise
            
    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Calculates the average word vector (document vector) for each text chunk.
        """
        if not texts:
            return np.array([])
            
        vectors = []
        for text in texts:
            doc = self.nlp(text)
            # doc.vector is the average of word vectors in the document block
            vectors.append(doc.vector)
            
        return np.array(vectors)
