import numpy as np

class FusionEngine:
    @staticmethod
    def fuse_metrics(metrics_dict: dict, fusion_config: dict):
        method = fusion_config.get("method", "average")
        
        if not metrics_dict:
            return np.array([[]])
            
        shape = list(metrics_dict.values())[0].shape
        
        if method == "average":
            fused = np.zeros(shape)
            for matrix in metrics_dict.values():
                fused += matrix
            return fused / len(metrics_dict)
            
        elif method == "weighted":
            weights = fusion_config.get("weights", {})
            fused = np.zeros(shape)
            total_weight = 0.0
            
            for name, matrix in metrics_dict.items():
                w = float(weights.get(name, 1.0))
                fused += matrix * w
                total_weight += w
                
            if total_weight > 0:
                return fused / total_weight
            return fused
            
        return list(metrics_dict.values())[0]
