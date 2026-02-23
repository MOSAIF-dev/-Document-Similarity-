import re
from typing import List, Dict, Any
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

# We assume 'punkt' and 'punkt_tab' have been downloaded in the setup

class ChunkingEngine:
    @staticmethod
    def chunk_document(text: str) -> Dict[str, Any]:
        """
        Splits a raw document text into pages, paragraphs, sentences, and words.
        For plain text, we approximate 'pages' by splitting on multiple newlines or character limits,
        but for this implementation we focus on Paragraphs, Sentences, and Words as the primary hierarchy.
        """
        if not text:
            return {"text": "", "paragraphs": []}

        # Normalize text slightly
        text = text.replace('\\r\\n', '\\n').replace('\\r', '\\n').strip()
        
        # Split by double newline for paragraphs, but if no double newline exists, treat whole text as one paragraph
        raw_paragraphs = [p.strip() for p in re.split(r'\\n\\s*\\n', text) if p.strip()]
        if not raw_paragraphs and text:
            raw_paragraphs = [text]
        
        paragraphs = []
        for i, p_text in enumerate(raw_paragraphs):
            # Tokenize into sentences
            sentences_text = sent_tokenize(p_text)
            
            # Fallback if sentence tokenizer fails on punctuation-less strings
            if not sentences_text and p_text:
                sentences_text = [p_text]
            
            sentences = []
            for j, s_text in enumerate(sentences_text):
                # Tokenize into words
                words = word_tokenize(s_text)
                
                sentences.append({
                    "id": f"p{i}_s{j}",
                    "text": s_text,
                    "words": words,
                    "word_count": len(words)
                })
                
            paragraphs.append({
                "id": f"p{i}",
                "text": p_text,
                "sentences": sentences,
                "sentence_count": len(sentences)
            })
            
        return {
            "text": text,
            "paragraphs": paragraphs,
            "paragraph_count": len(paragraphs)
        }

    @staticmethod
    def get_all_sentences(chunked_doc: Dict[str, Any]) -> List[str]:
        """Flat list of all sentences in the document."""
        sentences = []
        for p in chunked_doc.get("paragraphs", []):
            for s in p.get("sentences", []):
                sentences.append(s["text"])
        return sentences

    @staticmethod
    def get_all_sentence_dicts(chunked_doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Flat list of all sentence dictionaries (id, text, words) in the document."""
        sentences = []
        for p in chunked_doc.get("paragraphs", []):
            for s in p.get("sentences", []):
                sentences.append(s)
        return sentences
