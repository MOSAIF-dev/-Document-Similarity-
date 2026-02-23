import numpy as np
from sklearn.metrics.pairwise import (
    cosine_similarity,
    euclidean_distances,
    manhattan_distances
)
import Levenshtein
from scipy.spatial.distance import cdist

class MetricsEngine:
    @staticmethod
    def cosine(matrix1, matrix2):
        return np.clip(cosine_similarity(matrix1, matrix2), 0, 1)

    @staticmethod
    def euclidean(matrix1, matrix2):
        dist = euclidean_distances(matrix1, matrix2)
        return 1.0 / (1.0 + dist)

    @staticmethod
    def manhattan(matrix1, matrix2):
        dist = manhattan_distances(matrix1, matrix2)
        return 1.0 / (1.0 + dist)
        
    @staticmethod
    def minkowski(matrix1, matrix2, p=3):
        dist = cdist(matrix1, matrix2, 'minkowski', p=p)
        return 1.0 / (1.0 + dist)

    @staticmethod
    def jaccard_text(sentences1, sentences2):
        matrix = np.zeros((len(sentences1), len(sentences2)))
        for i, s1 in enumerate(sentences1):
            set1 = set(s1.split())
            for j, s2 in enumerate(sentences2):
                set2 = set(s2.split())
                intersection = len(set1.intersection(set2))
                union = len(set1.union(set2))
                matrix[i, j] = intersection / union if union > 0 else 0
        return matrix

    @staticmethod
    def edit_distance(sentences1, sentences2):
        matrix = np.zeros((len(sentences1), len(sentences2)))
        for i, s1 in enumerate(sentences1):
            for j, s2 in enumerate(sentences2):
                dist = Levenshtein.distance(s1, s2)
                max_len = max(len(s1), len(s2))
                matrix[i, j] = 1 - (dist / max_len) if max_len > 0 else 1
        return matrix
        
    @staticmethod
    def compute_similarity(method: str, vecs1, vecs2, sents1=None, sents2=None):
        if method == "cosine": return MetricsEngine.cosine(vecs1, vecs2)
        if method == "euclidean": return MetricsEngine.euclidean(vecs1, vecs2)
        if method == "manhattan": return MetricsEngine.manhattan(vecs1, vecs2)
        if method == "minkowski": return MetricsEngine.minkowski(vecs1, vecs2)
        if method == "jaccard": return MetricsEngine.jaccard_text(sents1, sents2)
        if method == "edit_distance": return MetricsEngine.edit_distance(sents1, sents2)
        return MetricsEngine.cosine(vecs1, vecs2)
