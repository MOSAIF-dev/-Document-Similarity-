import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF, TruncatedSVD
from rank_bm25 import BM25Okapi
from backend.plugins.robustness import RobustnessEngine

class RepresentationEngine:
    def __init__(self, config):
        self.method = config.get("method", "tfidf")
        
        # Support both single number or list for ngram_range
        ngram_val = config.get("ngram_range", [1, 1])
        if isinstance(ngram_val, list) and len(ngram_val) == 2:
            self.ngram_range = tuple(ngram_val)
        else:
            self.ngram_range = (1, 1)

        self.wordnet_expansion = config.get("wordnet_expansion", False)
        self.lsa_reduction = config.get("lsa_reduction", False)
        
        self.n_components = config.get("n_topics", 10)
        self.vectorizer = None
        self.topic_model = None
        self.bm25_model = None
        self.semantic_model = None
        self.corpus_tokens = []

    def fit(self, corpus: list):
        """ Fits the chosen representation model on the corpus """
        if self.wordnet_expansion:
            corpus = RobustnessEngine.expand_with_wordnet(corpus)

        if self.method == "bow":
            self.vectorizer = CountVectorizer(ngram_range=self.ngram_range)
            matrix = self.vectorizer.fit_transform(corpus)
            if self.lsa_reduction:
                self.topic_model = TruncatedSVD(n_components=min(50, matrix.shape[1]-1))
                self.topic_model.fit(matrix)
                
        elif self.method == "tfidf":
            self.vectorizer = TfidfVectorizer(ngram_range=self.ngram_range)
            matrix = self.vectorizer.fit_transform(corpus)
            if self.lsa_reduction:
                self.topic_model = TruncatedSVD(n_components=min(50, matrix.shape[1]-1))
                self.topic_model.fit(matrix)
        elif self.method in ["lda", "nmf"]:
            self.vectorizer = TfidfVectorizer(ngram_range=self.ngram_range, max_df=0.95, min_df=2)
            tfidf_matrix = self.vectorizer.fit_transform(corpus)
            if self.method == "lda":
                self.topic_model = LatentDirichletAllocation(n_components=self.n_components, random_state=42)
            else:
                self.topic_model = NMF(n_components=self.n_components, random_state=42)
            self.topic_model.fit(tfidf_matrix)
        elif self.method == "bm25":
            self.corpus_tokens = [doc.split(" ") for doc in corpus]
            self.bm25_model = BM25Okapi(self.corpus_tokens)
        elif self.method == "spacy":
            from backend.plugins.semantic_shallow import SpacySemanticEngine
            self.semantic_model = SpacySemanticEngine()
        elif self.method == "doc2vec":
            from backend.plugins.document_level import Doc2VecEngine
            self.semantic_model = Doc2VecEngine()
            self.semantic_model.fit(corpus)
        elif self.method == "sbert":
            from backend.plugins.transformer import SBERTEngine
            self.semantic_model = SBERTEngine()
            
    def transform(self, sentences: list):
        if self.wordnet_expansion:
            sentences = RobustnessEngine.expand_with_wordnet(sentences)

        if self.method in ["bow", "tfidf"]:
            matrix = self.vectorizer.transform(sentences)
            if self.lsa_reduction and self.topic_model:
                return self.topic_model.transform(matrix)
            return matrix.toarray()
        elif self.method in ["lda", "nmf"]:
            tfidf_matrix = self.vectorizer.transform(sentences)
            return self.topic_model.transform(tfidf_matrix)
        elif self.method == "bm25":
            # Return pseudo-vectors consisting of BM25 scores against the corpus
            tokens_list = [s.split(" ") for s in sentences]
            vecs = []
            for tokens in tokens_list:
                vecs.append(self.bm25_model.get_scores(tokens))
            return np.array(vecs)
        elif self.method in ["spacy", "doc2vec", "sbert"]:
            return self.semantic_model.encode(sentences)
        return []

