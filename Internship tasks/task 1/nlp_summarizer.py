#!/usr/bin/env python3
"""
CODETECH SOLUTION - SEMESTER VACATION INTERNSHIP
NLP Article Summarization Tool
Author: [Your Name]
Description: Extractive summarizer using word frequency scoring.
"""

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import Counter
import string
import textwrap

# Download required NLTK datasets (runs automatically if missing)
for resource in ["punkt", "stopwords"]:
    try:
        nltk.data.find(f"tokenizers/{resource}" if resource != "stopwords" else f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


class ArticleSummarizer:
    """Extractive text summarizer using NLP frequency-based scoring."""
    
    def __init__(self, summary_sentences=3):
        self.summary_sentences = summary_sentences
        self.stop_words = set(stopwords.words("english"))
        
    def _tokenize_and_clean(self, text: str) -> list[str]:
        """Convert text to lowercase tokens and remove stopwords/punctuation."""
        tokens = word_tokenize(text.lower())
        return [t for t in tokens if t not in self.stop_words and t not in string.punctuation]
    
    def _compute_word_scores(self, clean_tokens: list[str]) -> dict[str, float]:
        """Calculate normalized word frequency scores."""
        freq = Counter(clean_tokens)
        max_freq = max(freq.values()) if freq else 1
        return {word: count / max_freq for word, count in freq.items()}
    
    def _score_sentences(self, sentences: list[str], word_scores: dict[str, float]) -> dict[int, float]:
        """Assign a relevance score to each sentence based on word importance."""
        scores = {}
        for idx, sent in enumerate(sentences):
            sent_tokens = word_tokenize(sent.lower())
            scores[idx] = sum(word_scores.get(t, 0) for t in sent_tokens)
        return scores
    
    def summarize(self, text: str) -> str:
        """Generate a concise summary from the input article."""
        text = text.strip()
        if not text:
            return "⚠️ Input text is empty."
            
        sentences = sent_tokenize(text)
        if len(sentences) <= self.summary_sentences:
            return text  # Already concise
            
        # NLP Pipeline
        clean_tokens = self._tokenize_and_clean(text)
        word_scores = self._compute_word_scores(clean_tokens)
        sentence_scores = self._score_sentences(sentences, word_scores)
        
        # Select top-N sentences and preserve original reading order
        top_indices = sorted(
            sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:self.summary_sentences]
        )
        
        summary = " ".join(sentences[i] for i in top_indices)
        return summary


def display_output(title: str, content: str, width=80):
    """Format console output for readability."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)
    print(textwrap.fill(content, width=width))


def main():
    # 📝 Sample Input Article
    sample_article = """
    Artificial Intelligence (AI) is transforming industries worldwide by enabling machines to perform tasks that typically require human intelligence. 
    Machine learning, a core subset of AI, allows systems to improve automatically through experience and data exposure. 
    Deep learning takes this further by utilizing multi-layered neural networks to recognize complex patterns in large datasets. 
    Natural Language Processing (NLP) bridges the gap between human communication and computer understanding, powering virtual assistants, translation tools, and sentiment analysis systems. 
    In healthcare, AI algorithms assist in early disease detection and personalized treatment planning. 
    Financial institutions leverage predictive models for fraud detection and algorithmic trading. 
    Despite its rapid advancement, AI raises important ethical questions regarding data privacy, algorithmic bias, and workforce displacement. 
    Researchers and policymakers are collaborating to establish transparent, fair, and secure AI frameworks. 
    The future of AI depends on balancing innovation with responsible governance to maximize societal benefits.
    """

    # Initialize Tool
    summarizer = ArticleSummarizer(summary_sentences=3)
    
    # Generate Summary
    summary_text = summarizer.summarize(sample_article)
    
    # Console Output
    display_output("📖 ORIGINAL ARTICLE", sample_article)
    display_output("✨ NLP-GENERATED SUMMARY", summary_text)
    print("\n✅ Summarization complete. Ready for CodeTech internship submission.\n")


if __name__ == "__main__":
    main()