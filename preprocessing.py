import re
import inflect
from g2p_en import G2p
import nltk

# Download necessary NLTK corpora
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')

# Initialize components
p = inflect.engine()
g2p_converter = G2p()

class TextNormalizer:
    def __init__(self):
        pass

    def expand_numbers(self, text):
        """Converts numbers in text to their word equivalents."""
        # Find all numbers in the text
        tokens = nltk.word_tokenize(text)
        normalized_tokens = []
        for token in tokens:
            if token.isdigit():
                normalized_tokens.append(p.number_to_words(token))
            else:
                normalized_tokens.append(token)
        
        # Simple detokenization
        normalized_text = " ".join(normalized_tokens)
        normalized_text = re.sub(r'\s+([?.!",\'])(?:\s|$)', r'\1 ', normalized_text)
        return normalized_text.strip()

    def normalize(self, text):
        text = self.expand_numbers(text)
        text = text.lower()
        return text

class PronunciationGenerator:
    def __init__(self):
        self.g2p = g2p_converter

    def generate_phonemes(self, text):
        """Converts normalized text into phonemes."""
        phonemes = self.g2p(text)
        return phonemes

if __name__ == "__main__":
    # Internal test
    normalizer = TextNormalizer()
    generator = PronunciationGenerator()
    
    sample_text = "The system will generate 100 random numbers."
    print(f"Original Text: {sample_text}")
    
    norm_text = normalizer.normalize(sample_text)
    print(f"Normalized Text: {norm_text}")
    
    phonemes = generator.generate_phonemes(norm_text)
    print(f"Phonemes: {phonemes}")
