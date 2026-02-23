import numpy as np
from rouge_score import rouge_scorer
from datasketch import MinHash

class StructuralEngine:
    @staticmethod
    def rouge(sentences1, sentences2, rouge_type='rougeL'):
        scorer = rouge_scorer.RougeScorer([rouge_type], use_stemmer=True)
        matrix = np.zeros((len(sentences1), len(sentences2)))
        for i, s1 in enumerate(sentences1):
            for j, s2 in enumerate(sentences2):
                scores = scorer.score(s2, s1) # target, prediction
                matrix[i, j] = scores[rouge_type].fmeasure
        return matrix

    @staticmethod
    def lcs_length(s1, s2):
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i - 1] == s2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]

    @staticmethod
    def lcs(sentences1, sentences2):
        matrix = np.zeros((len(sentences1), len(sentences2)))
        for i, s1 in enumerate(sentences1):
            for j, s2 in enumerate(sentences2):
                l_len = StructuralEngine.lcs_length(s1, s2)
                max_len = max(len(s1), len(s2))
                matrix[i, j] = l_len / max_len if max_len > 0 else 1
        return matrix

    @staticmethod
    def minhash(sentences1, sentences2, num_perm=128, shingle_size=3):
        def get_minhash(text):
            m = MinHash(num_perm=num_perm)
            words = text.split()
            for k in range(len(words) - shingle_size + 1):
                shingle = " ".join(words[k:k+shingle_size])
                m.update(shingle.encode('utf8'))
            if len(words) < shingle_size:
                m.update(text.encode('utf8'))
            return m
            
        mh1 = [get_minhash(s) for s in sentences1]
        mh2 = [get_minhash(s) for s in sentences2]
        
        matrix = np.zeros((len(sentences1), len(sentences2)))
        for i, m1 in enumerate(mh1):
            for j, m2 in enumerate(mh2):
                matrix[i, j] = m1.jaccard(m2)
        return matrix
        
    @staticmethod
    def compute_structural(method: str, sents1, sents2):
        if method == "rouge": return StructuralEngine.rouge(sents1, sents2)
        if method == "lcs": return StructuralEngine.lcs(sents1, sents2)
        if method == "minhash": return StructuralEngine.minhash(sents1, sents2)
        return np.zeros((len(sents1), len(sents2)))
