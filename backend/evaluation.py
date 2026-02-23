import json
import numpy as np
from typing import List, Dict
from sklearn.metrics import precision_score, recall_score, f1_score
from scipy.stats import pearsonr, spearmanr
from backend.pipeline import SystemPipeline

# Dummy STS-B (Semantic Textual Similarity Benchmark) subset 
# Scores are normalized to 0.0-1.0 (where 1.0 means exact meaning overlap)
STS_DATASET = [
    {"text1": "A man is playing a flute.", "text2": "A man is playing a bamboo flute.", "score": 0.95},
    {"text1": "A man is eating food.", "text2": "A man is eating a piece of bread.", "score": 0.75},
    {"text1": "A girl is styling her hair.", "text2": "A girl is brushing her hair.", "score": 0.80},
    {"text1": "A group of men play soccer on the beach.", "text2": "A group of boys are playing soccer on the beach.", "score": 0.85},
    {"text1": "One woman is measuring another woman's ankle.", "text2": "A woman measures another woman's ankle.", "score": 1.0},
    {"text1": "A man is cutting up a cucumber.", "text2": "A man is slicing a cucumber.", "score": 0.90},
    {"text1": "A man is playing a harp.", "text2": "A man is playing a keyboard.", "score": 0.15},
    {"text1": "A woman is reading a book.", "text2": "A man is driving a car.", "score": 0.0},
    {"text1": "The dog is sleeping on the couch.", "text2": "The cat is awake on the floor.", "score": 0.05}
]

class EvaluationEngine:
    @staticmethod
    def evaluate_pipeline(config: Dict) -> Dict:
        """
        Runs the specified configuration over the benchmark dataset.
        Calculates Pearson/Spearman correlation for continuous scores, 
        and Precision/Recall/F1 for binary classification (Threshold > 0.6).
        """
        predictions = []
        ground_truths = []
        
        for item in STS_DATASET:
            res = SystemPipeline.run_analysis(item["text1"], item["text2"], config)
            pred_score = res.get("overall_similarity", 0.0) / 100.0
            predictions.append(pred_score)
            ground_truths.append(item["score"])
            
        # Pearson and Spearman correlations
        pearson_corr, _ = pearsonr(predictions, ground_truths)
        spearman_corr, _ = spearmanr(predictions, ground_truths)
        
        # Binarize for classification metrics (Threshold at 0.6)
        binary_preds = [1 if p >= 0.6 else 0 for p in predictions]
        binary_truths = [1 if t >= 0.6 else 0 for t in ground_truths]
        
        precision = precision_score(binary_truths, binary_preds, zero_division=0)
        recall = recall_score(binary_truths, binary_preds, zero_division=0)
        f1 = f1_score(binary_truths, binary_preds, zero_division=0)
        
        return {
            "pearson": round(pearson_corr, 3),
            "spearman": round(spearman_corr, 3),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3)
        }

if __name__ == "__main__":
    # Baseline 1: Standard TF-IDF
    config_tfidf = {
        "mode": "manual",
        "representation": {"method": "tfidf", "wordnet_expansion": False, "lsa_reduction": False},
        "similarity": ["cosine"],
        "structural": [],
        "fusion": {"method": "average"}
    }

    # Baseline 2: BM25 + MinHash + Euclidean
    config_robust_classical = {
        "mode": "manual",
        "representation": {"method": "bm25", "wordnet_expansion": True, "lsa_reduction": False},
        "similarity": ["euclidean"],
        "structural": ["minhash"],
        "fusion": {"method": "average"}
    }
    
    # Baseline 3: SBERT Contextual (The Golden Standard Target)
    config_sbert = {
        "mode": "manual",
        "representation": {"method": "sbert"},
        "similarity": ["cosine"],
        "structural": [],
        "fusion": {"method": "average"}
    }
    
    print("--- EVALUATION ABLATION STUDY ---")
    print(f"Dataset Size: {len(STS_DATASET)} Sentence Pairs")
    print("\n1) Evaluating TF-IDF Baseline...")
    print(EvaluationEngine.evaluate_pipeline(config_tfidf))
    
    print("\n2) Evaluating Enhanced Classical (BM25 + WordNet + MinHash)...")
    print(EvaluationEngine.evaluate_pipeline(config_robust_classical))

    print("\n3) Evaluating SBERT Semantic Transformer Engine...")
    print(EvaluationEngine.evaluate_pipeline(config_sbert))
