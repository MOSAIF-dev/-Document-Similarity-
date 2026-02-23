import numpy as np
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity

class SimilarityEngine:
    @staticmethod
    def cosine(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Computes cosine similarity between two 1D vectors."""
        if vec1.size == 0 or vec2.size == 0:
            return 0.0
        # reshape for sklearn
        v1 = vec1.reshape(1, -1)
        v2 = vec2.reshape(1, -1)
        return float(cosine_similarity(v1, v2)[0][0])

    @staticmethod
    def compute_matrix(source_vectors: np.ndarray, target_vectors: np.ndarray) -> np.ndarray:
        """Computes full similarity matrix between two sets of vectors."""
        if source_vectors.size == 0 or target_vectors.size == 0:
            return np.array([])
        return cosine_similarity(source_vectors, target_vectors)

    @staticmethod
    def generate_alignment_graph(source_chunks: List[Dict[str, Any]], 
                                 target_chunks: List[Dict[str, Any]], 
                                 similarity_matrix: np.ndarray, 
                                 threshold: float = 0.5,
                                 use_adaptive: bool = True) -> List[Dict[str, Any]]:
        """
        Takes the sentences and the computed similarity matrix, 
        and returns edges that exceed the dynamically calculated threshold lock limit.
        Includes a sentence-length penalty.
        """
        edges = []
        if similarity_matrix.size == 0:
            return edges

        # Adaptive thresholding (mean + std)
        if use_adaptive:
            mean_sim = float(np.mean(similarity_matrix))
            std_sim = float(np.std(similarity_matrix))
            dynamic_threshold = max(threshold, min(0.85, mean_sim + std_sim))
        else:
            dynamic_threshold = threshold

        for i, source_sent in enumerate(source_chunks):
            for j, target_sent in enumerate(target_chunks):
                sim_score = float(similarity_matrix[i][j])
                
                # Length normalization penalty
                len_s = source_sent.get("word_count", max(len(source_sent["text"].split()), 2))
                len_t = target_sent.get("word_count", max(len(target_sent["text"].split()), 2))
                
                # Length factor: penalty applying to sentences with > 10 avg words
                avg_len = (len_s + len_t) / 2.0
                length_factor = 1.0 / np.log10(max(10.0, avg_len))
                adjusted_score = sim_score * length_factor if length_factor < 1.0 else sim_score

                if adjusted_score >= dynamic_threshold:
                    edges.append({
                        "source": source_sent["id"],
                        "target": target_sent["id"],
                        "score": round(adjusted_score, 4),
                        "type": "semantic_match"
                    })
        return edges

    @staticmethod
    def hybrid_score(score_lexical: float, score_semantic: float, weight_semantic: float = 0.7) -> float:
        """
        Hybrid fusion logic: Score = (1 - weight_semantic)*lexical + weight_semantic*semantic
        """
        weight_lexical = 1.0 - weight_semantic
        return (weight_lexical * score_lexical) + (weight_semantic * score_semantic)

    @staticmethod
    def compute_dynamic_weights(source_texts: List[str], target_texts: List[str]) -> Tuple[float, float]:
        """
        Dynamically calculates optimal weights for Lexical and Semantic scores based on vocabulary overlap.
        Returns: (weight_lexical, weight_semantic)
        """
        if not source_texts or not target_texts:
            return (0.3, 0.7)
            
        full_source = set(" ".join(source_texts).lower().split())
        full_target = set(" ".join(target_texts).lower().split())
        
        intersection = len(full_source.intersection(full_target))
        union = len(full_source.union(full_target))
        overlap_ratio = intersection / union if union > 0 else 0.0
        
        # If vocabulary overlap is very high (> 25%), boost lexical impact
        if overlap_ratio > 0.25:
            return (0.6, 0.4)
        # If vocabulary overlap is low (< 10%), it's likely a paraphrase where semantic meaning is paramount
        elif overlap_ratio < 0.10:
            return (0.2, 0.8)
        else:
            return (0.4, 0.6)
