import nltk
from nltk.corpus import wordnet
from typing import List

class RobustnessEngine:
    @staticmethod
    def expand_with_wordnet(texts: List[str]) -> List[str]:
        """
        Takes a list of document strings (or sentences) and appends WordNet synonyms
        for the nouns/verbs/adjectives to artificially expand the lexical overlap
        potential for classical algorithms (BoW, TF-IDF).
        """
        expanded_texts = []
        for text in texts:
            words = text.split()
            synonyms = set(words)
            for word in words:
                # Get synsets for the word
                for syn in wordnet.synsets(word):
                    for lemma in syn.lemmas():
                        synonyms.add(lemma.name().replace('_', ' '))
                        
            expanded_texts.append(" ".join(synonyms))
            
        return expanded_texts
