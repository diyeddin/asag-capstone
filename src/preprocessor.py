import re
import pandas as pd

class TextPreprocessor:
    """Handles text cleaning, normalization, and preparation for modeling."""
    def __init__(self):
        self.contractions_dict = {
            "ain't": "am not", "aren't": "are not", "can't": "cannot", "'cause": "because",
            "could've": "could have", "couldn't": "could not", "didn't": "did not",
            "doesn't": "does not", "don't": "do not", "hadn't": "had not",
            "hasn't": "has not", "haven't": "have not", "he'd": "he would",
            "he'll": "he will", "he's": "he is", "how'd": "how did",
            "how'll": "how will", "how's": "how is", "i'd": "i would",
            "i'll": "i will", "i'm": "i am", "i've": "i have",
            "isn't": "is not", "it'd": "it would", "it'll": "it will",
            "it's": "it is", "let's": "let us", "ma'am": "madam",
            "might've": "might have", "mightn't": "might not", "must've": "must have",
            "mustn't": "must not", "needn't": "need not", "she'd": "she would",
            "she'll": "she will", "she's": "she is", "should've": "should have",
            "shouldn't": "should not", "that's": "that is", "there's": "there is",
            "they'd": "they would", "they'll": "they will", "they're": "they are",
            "they've": "they have", "wasn't": "was not", "we'd": "we would",
            "we'll": "we will", "we're": "we are", "we've": "we have",
            "weren't": "were not", "what'll": "what will", "what're": "what are",
            "what's": "what is", "what've": "what have", "where'd": "where did",
            "where's": "where is", "who'll": "who will", "who's": "who is",
            "who've": "who have", "won't": "will not", "wouldn't": "would not",
            "you'd": "you would", "you'll": "you will", "you're": "you are",
            "you've": "you have"
        }
        # Add apostrophe-less versions
        self.expanded_contractions_dict = {}
        for key, value in self.contractions_dict.items():
            self.expanded_contractions_dict[key] = value
            key_no_apostrophe = key.replace("'", "")
            if key_no_apostrophe != key:
                self.expanded_contractions_dict[key_no_apostrophe] = value

    def _expand_contractions(self, text: str) -> str:
        """Expands common English contractions, handling both versions."""
        sorted_keys = sorted(self.expanded_contractions_dict.keys(), key=len, reverse=True)
        contractions_re = re.compile('(%s)' % '|'.join(map(re.escape, sorted_keys)))
        def replace(match):
            return self.expanded_contractions_dict[match.group(0)]
        return contractions_re.sub(replace, text)

    def _clean_text(self, text: str) -> str:
        """Converts to lowercase and removes special characters."""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s.,!?-]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def preprocess_text(self, text: str) -> str:
        """Applies all cleaning steps to a single text string."""
        text = self._expand_contractions(text)
        text = self._clean_text(text)
        return text

    def process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies all preprocessing to the main DataFrame."""
        print("Applying text preprocessing...")
        df['student_answer'] = df['student_answer'].apply(self.preprocess_text)
        df['reference_answer'] = df['reference_answer'].apply(self.preprocess_text)
        print("Normalizing scores...")
        df['normalized_score'] = df['score'] / 5.0
        print("Preprocessing complete.")
        return df