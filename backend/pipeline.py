from typing import Dict, Any, List
import numpy as np
from backend.chunking import ChunkingEngine
from backend.plugins.representation import RepresentationEngine
from backend.plugins.metrics import MetricsEngine
from backend.plugins.structural import StructuralEngine
from backend.plugins.fusion import FusionEngine
from backend.similarity import SimilarityEngine

class SystemPipeline:
    @staticmethod
    def run_analysis(source_text: str, target_text: str, config: Dict[str, Any]):
        # 1. Chunking
        source_chunks = ChunkingEngine.chunk_document(source_text)
        target_chunks = ChunkingEngine.chunk_document(target_text)
        
        source_sentences = ChunkingEngine.get_all_sentences(source_chunks)
        target_sentences = ChunkingEngine.get_all_sentences(target_chunks)
        
        source_dicts = ChunkingEngine.get_all_sentence_dicts(source_chunks)
        target_dicts = ChunkingEngine.get_all_sentence_dicts(target_chunks)
        
        if not source_sentences or not target_sentences:
            return {"error": "Insufficient text data"}
            
        # Parse configs for the layers
        rep_config = config.get("representation", {"method": "tfidf"})
        sim_metrics = config.get("similarity", ["cosine"])
        struct_metrics = config.get("structural", [])
        fusion_config = config.get("fusion", {"method": "average"})
        
        # 2. Representation Layer
        rep_engine = RepresentationEngine(rep_config)
        rep_engine.fit(source_sentences + target_sentences)
        
        source_vecs = rep_engine.transform(source_sentences)
        target_vecs = rep_engine.transform(target_sentences)
        
        # 3. Similarity Layer (Spatial / Vector-based)
        metrics_results = {}
        for metric in sim_metrics:
            matrix = MetricsEngine.compute_similarity(
                method=metric, 
                vecs1=source_vecs, 
                vecs2=target_vecs, 
                sents1=source_sentences, 
                sents2=target_sentences
            )
            metrics_results[metric] = matrix

        # 4. Structural Similarity Layer
        for metric in struct_metrics:
            matrix = StructuralEngine.compute_structural(
                method=metric,
                sents1=source_sentences,
                sents2=target_sentences
            )
            metrics_results[metric] = matrix
            
        # Ensure we have at least one matrix
        if not metrics_results:
            # Fallback if config is completely empty
            matrix = MetricsEngine.compute_similarity("cosine", source_vecs, target_vecs, source_sentences, target_sentences)
            metrics_results["cosine"] = matrix

        # 5. Fusion Layer
        fused_matrix = FusionEngine.fuse_metrics(metrics_results, fusion_config)
        
        if fused_matrix.size > 0:
            overall_similarity = float(np.mean(np.max(fused_matrix, axis=1))) * 100
        else:
            overall_similarity = 0.0

        model_results = {}
        for metric, matrix in metrics_results.items():
            if matrix.size > 0:
                score = round(float(np.mean(np.max(matrix, axis=1))) * 100, 1)
            else:
                score = 0.0
            model_results[metric.upper()] = {"score": score, "status": "Success", "type": "Metric"}

        sys_mode = config.get("mode", "auto")
        thresh_cfg = config.get("threshold", {})
        base_thresh = thresh_cfg.get("value", 0.6) if sys_mode == "manual" else 0.6
        use_adaptive_thresh = thresh_cfg.get("type", "adaptive") == "adaptive" if sys_mode == "manual" else True

        alignment_graph = SimilarityEngine.generate_alignment_graph(
            source_dicts, 
            target_dicts, 
            fused_matrix, 
            threshold=base_thresh,
            use_adaptive=use_adaptive_thresh
        )

        return {
            "overall_similarity": round(overall_similarity, 1),
            "model_results": model_results,
            "source_chunks": source_chunks,
            "target_chunks": target_chunks,
            "alignment_graph": alignment_graph,
            "similarity_matrix": fused_matrix.tolist() if fused_matrix.size > 0 else []
        }
