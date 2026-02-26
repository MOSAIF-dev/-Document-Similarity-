from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List

class SBERTEngine:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initializes the Sentence-BERT (SBERT) transformer model.
        all-MiniLM-L6-v2 is fast, lightweight, and perfect for real-time document chunk similarity.
        """
        self.model = SentenceTransformer(model_name)
        
    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encodes a list of sentences/paragraphs into dense contextualized vectors.
        """
        if not texts:
            return np.array([])
            
        # SBERT natively returns a numpy array of shape (len(texts), hidden_dim)
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings
