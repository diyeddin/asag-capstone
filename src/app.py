import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["PYTHONHASHSEED"] = "42"

import streamlit as st
import tensorflow as tf
try:
    keras = tf.keras
except:
    import keras
import numpy as np
import re
import random
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Set all random seeds for reproducibility
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)
if hasattr(tf, 'set_random_seed'):
    tf.set_random_seed(42)

# ----------------- Model Loading and Prediction Logic -----------------
@tf.keras.utils.register_keras_serializable(package="Custom")
def absolute_difference(vectors):
    return tf.abs(vectors[0] - vectors[1])

STOP_WORDS = set([
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'as', 'at',
    'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can', 'did', 'do',
    'does', 'doing', 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'has', 'have',
    'having', 'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'i', 'if', 'in',
    'into', 'is', 'it', 'its', 'itself', 'just', 'me', 'more', 'most', 'my', 'myself', 'no', 'nor', 'not',
    'now', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over',
    'own', 's', 'same', 'she', 'should', 'so', 'some', 'such', 't', 'than', 'that', 'the', 'their',
    'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', 'this', 'those', 'through', 'to',
    'too', 'under', 'until', 'up', 'very', 'was', 'we', 'were', 'what', 'when', 'where', 'which',
    'while', 'who', 'whom', 'why', 'will', 'with', 'you', 'your', 'yours', 'yourself', 'yourselves'
])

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
        
        # This creates a pattern like \b(word1|word2)\b
        pattern = r'\b(%s)\b' % '|'.join(map(re.escape, sorted_keys))
        contractions_re = re.compile(pattern)
        
        def replace(match):
            return self.expanded_contractions_dict[match.group(0)]
            
        return contractions_re.sub(replace, text)

    def _clean_text(self, text: str) -> str:
        """Converts to lowercase and removes special characters."""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s.,!?\-()-*]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def preprocess_text(self, text: str) -> str:
        """Applies all cleaning steps to a single text string."""
        if not text or not isinstance(text, str):
            return ""
        text = self._expand_contractions(text)
        text = self._clean_text(text)
        return text

@st.cache_resource
def get_sbert_model():
    """Loads and caches the fine-tuned Sentence-BERT model."""
    try:
        model = SentenceTransformer('../models/base/fine_tuned_sbert_best')
        return model
    except Exception as e:
        st.error(f"Error loading SBERT model: {e}")
        st.error("Please make sure the 'fine_tuned_sbert_best' model directory is inside a 'models' folder.")
        return None

@st.cache_resource
def get_keras_model():
    """Loads and caches the trained Keras regression head."""
    try:
        custom_objects = {
            'absolute_difference': absolute_difference,
            'Custom>absolute_difference': absolute_difference,
        }
        
        keras_file_path = '../models/base/best_regression_model.keras'
        # Try multiple loading strategies
        errors = []
        # Strategy 1: Load .keras with tf.keras
        try:
            import os
            if os.path.exists(keras_file_path):
                model = tf.keras.models.load_model(
                    keras_file_path,
                    custom_objects=custom_objects
                )
                return model
        except Exception as e:
            errors.append(f"Failed loading .keras with tf.keras: {str(e)}")
        
        # Strategy 2: Load .keras with standalone keras
        try:
            import os
            import keras
            if os.path.exists(keras_file_path):
                model = keras.models.load_model(
                    keras_file_path,
                    custom_objects=custom_objects
                )
                return model
        except Exception as e:
            errors.append(f"Failed loading .keras with standalone keras: {str(e)}")
        
        # If we got here, none of the strategies worked
        st.error("All model loading strategies failed")
        for i, error in enumerate(errors, 1):
            st.error(f"Strategy {i} error: {error}")
        return None
    except Exception as e:
        st.error(f"Error in model loading process: {e}")
        st.error("Please make sure the model files exist in the 'models/base' folder.")
        return None

class AnswerScorer:
    """
    A class to encapsulate the full prediction pipeline.
    """
    def __init__(self, sbert_model, keras_model):
        self.sbert_model = sbert_model
        self.keras_model = keras_model
        self.preprocessor = TextPreprocessor()
        self.last_raw_score = 0.0
        self.score_was_adjusted = False
        self.adjustment_reason = ""
        self.cosine_similarity = 0.0

    # --- NEW: SECOND GUARDRAIL ---
    def _is_topically_relevant(self, text1: str, text2: str, threshold: float = 0.1) -> bool:
        """
        Checks if two texts share a minimum percentage of keywords (non-stopwords).
        This acts as a topical relevance filter.
        """
        # Get keywords by splitting, lowercasing, and removing stopwords
        words1 = set(word for word in text1.lower().split() if word not in STOP_WORDS)
        words2 = set(word for word in text2.lower().split() if word not in STOP_WORDS)
        
        if not words1 or not words2:
            return False # Cannot be relevant if one text has no keywords

        # Calculate the Jaccard similarity (intersection over union)
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        overlap_percentage = intersection / union if union > 0 else 0
        
        return overlap_percentage >= threshold

    def predict_score(self, reference_answer: str, student_answer: str) -> float:
        """
        Takes two strings and returns a predicted score from 0 to 5.
        """
        if not self.sbert_model or not self.keras_model:
            return -1.0 # Return an error code if models aren't loaded

        # Apply preprocessing identical to training data preparation
        student_answer_clean = self.preprocessor.preprocess_text(student_answer)
        reference_answer_clean = self.preprocessor.preprocess_text(reference_answer)
        
        # # Calculate word counts for length-based checks
        # word_count = len(student_answer_clean.split())
        # ref_word_count = len(reference_answer_clean.split())
        
        # Stage 1: Create embeddings with the SBERT model
        # We need to wrap the inputs in lists
        reference_embedding = self.sbert_model.encode([reference_answer_clean]) 
        student_embedding = self.sbert_model.encode([student_answer_clean])
        
        # Calculate and store the cosine similarity for debugging
        self.cosine_similarity = float(cosine_similarity(student_embedding, reference_embedding)[0][0])

        # Stage 2: Predict with the Keras head
        # The Keras model expects a list of two NumPy arrays
        prediction_normalized = self.keras_model.predict(
            [student_embedding, reference_embedding]
        ).flatten()[0]
        
        # De-normalize the score from [0, 1] to [0, 5]
        # Convert to Python float to avoid TensorFlow type issues
        raw_predicted_score = float(prediction_normalized * 5.0)
        
        # Store the raw score for debugging display
        self.last_raw_score = raw_predicted_score
        
        # --- GUARDRAIL 2: Check for topical relevance after getting the raw score
        # if not self._is_topically_relevant(reference_answer_clean, student_answer_clean):
        #     self.score_was_adjusted = True
        #     self.adjustment_reason = "Score set to 0.0: Answer is not on the same topic as the reference."
        #     return 0.0
        
        # # Apply sanity checks for minimal answers
        # if len(student_answer_clean) < 5 or word_count < 3 or word_count < ref_word_count * 0.1:
        #     self.score_was_adjusted = True
        #     self.adjustment_reason = f"Score set to 0.0: Answer too short ({word_count} words)"
        #     return 0.0  # Return a zero score for meaninglessly short answers
        
        # # Apply common-sense adjustment based on length difference
        # # Extremely short answers can't possibly contain all required information
        # length_ratio = min(word_count / max(1, ref_word_count), 1.0)
        
        # # If answer is significantly shorter than reference, cap the score
        # # Commented out as it may no longer be needed with other guardrails
        # if length_ratio < 0.5 and raw_predicted_score > 2.5:
        #     adjusted_score = min(raw_predicted_score, 2.5)  # Cap score for very short answers
        #     # Store information about the adjustment for debugging
        #     self.score_was_adjusted = True
        #     self.adjustment_reason = f"Score capped at 2.5 due to short length ratio ({length_ratio:.2f})"
        #     return adjusted_score
        
        # --- POST-PROCESSING CALIBRATION STEP ---
        # Apply bias correction for low scores (applied AFTER all other guardrails)
        # Based on analysis that the model tends to overestimate low scores
        final_score = raw_predicted_score
        # if raw_predicted_score <= 3.0:
        #     # Apply a calibration factor to adjust low scores downward
        #     # This factor can be tuned based on evaluation results
        #     adjustment_factor = 0.75  # 25% reduction for low scores
        #     final_score = raw_predicted_score * adjustment_factor
        #     
        #     self.score_was_adjusted = True
        #     self.adjustment_reason = f"Calibration: Low score ({raw_predicted_score:.2f}) adjusted down by 25%"
        #     return final_score
        # --- END OF CALIBRATION STEP ---
            
        self.score_was_adjusted = False
        return raw_predicted_score

# ----------------- Streamlit User Interface -----------------

# Set the page title and a header
st.set_page_config(page_title="Automatic Answer Scorer", layout="wide")
st.title("📝 Automatic Short Answer Scorer")
st.write("This application uses a two-stage Siamese Sentence-BERT model to predict a score for a student's answer based on a reference answer.")

# Load the models and create the scorer instance
sbert_model = get_sbert_model()
keras_model = get_keras_model()

if sbert_model and keras_model:
    scorer = AnswerScorer(sbert_model, keras_model)

    # Create two columns for the input fields
    col1, col2 = st.columns(2)

    with col1:
        reference_answer_input = st.text_area(
            "**Enter the Reference (Correct) Answer:**", 
            height=200,
            value="A stack is a linear data structure that follows the Last-In, First-Out (LIFO) principle. Elements can be added (pushed) and removed (popped) only from the top."
        )

    with col2:
        student_answer_input = st.text_area(
            "**Enter the Student's Answer:**",
            height=200,
            value="a stack is a data structure where the last thing you add is the first thing to be removed."
        )

    # Create a button to trigger the scoring
    if st.button("Calculate Score", type="primary"):
        if not reference_answer_input.strip() or not student_answer_input.strip():
            st.warning("Please enter both a reference answer and a student answer.")
        else:
            with st.spinner('Calculating...'):
                predicted_score = scorer.predict_score(reference_answer_input, student_answer_input)
            
            # Display the result in a visually appealing way
            st.subheader("Predicted Score")
            st.metric(label="Score (out of 5)", value=f"{predicted_score:.2f}")
            
            # Add debugging info in an expandable section
            with st.expander("Debug Information"):
                # Get preprocessed versions for debugging
                preprocessor = TextPreprocessor()
                ref_processed = preprocessor.preprocess_text(reference_answer_input)
                student_processed = preprocessor.preprocess_text(student_answer_input)
                
                st.write("**Prediction Details:**")
                # Show both raw and final scores
                st.write(f"- Raw model score (before guardrails): {scorer.last_raw_score:.4f}/5.0")
                st.write(f"- Final score (after guardrails): {predicted_score:.4f}/5.0")
                st.write(f"- Normalized model output: {scorer.last_raw_score/5.0:.4f} (0-1 range)")
                
                # Display SBERT embedding similarity
                st.write("**Semantic Similarity:**")
                similarity_percentage = scorer.cosine_similarity * 100
                st.write(f"- SBERT cosine similarity: {scorer.cosine_similarity:.4f} ({similarity_percentage:.1f}%)")
                # Add a small bar visualization for the similarity
                st.progress(max(0, min(1, scorer.cosine_similarity)))
                
                # Color-code the similarity interpretation
                if similarity_percentage >= 80:
                    st.success(f"✓ High semantic similarity ({similarity_percentage:.1f}%)")
                elif similarity_percentage >= 50:
                    st.info(f"ℹ️ Moderate semantic similarity ({similarity_percentage:.1f}%)")
                else:
                    st.error(f"✗ Low semantic similarity ({similarity_percentage:.1f}%)")
                
                # Calculate and display score difference if adjusted
                if scorer.score_was_adjusted:
                    score_difference = abs(scorer.last_raw_score - predicted_score)
                    st.warning(f"⚠️ Score was adjusted by {score_difference:.2f} points: {scorer.adjustment_reason}")
                
                st.write("**Input Statistics:**")
                st.write(f"- Reference answer length: {len(reference_answer_input)} characters, {len(reference_answer_input.split())} words")
                st.write(f"- Student answer length: {len(student_answer_input)} characters, {len(student_answer_input.split())} words")
                st.write(f"- Length ratio: {len(student_answer_input.split()) / max(1, len(reference_answer_input.split())):.2f}")
                
                st.write("**Preprocessing:**")
                st.write("*Original Reference:*")
                st.text(reference_answer_input)
                st.write("*Preprocessed Reference:*")
                st.text(ref_processed)
                st.write("*Original Student Answer:*")
                st.text(student_answer_input)
                st.write("*Preprocessed Student Answer:*")
                st.text(student_processed)
                
                # Add notes about scoring adjustments
                st.write("**Guardrails (All Currently Disabled):**")
                st.write("1️⃣ ~~**Length-based guardrails:**~~")
                st.write("- ~~Very short answers (< 3 words or < 10% of reference) automatically receive a score of 0~~")
                st.write("- ~~Answers less than half the length of the reference may have scores capped at 2.5~~")
                st.write("2️⃣ ~~**Topical relevance guardrail:**~~")
                st.write("- ~~Answers that don't share enough keywords with the reference receive a score of 0~~")
                st.write("- ~~Current threshold: 10% keyword similarity using Jaccard similarity~~")
                st.write("3️⃣ ~~**Post-processing calibration:**~~")
                st.write("- ~~Low scores (≤3.0) are adjusted down by 25% to correct for model bias~~")
                st.write("- ~~Applied after all other guardrails have been evaluated~~")
                st.write("4️⃣ **Preprocessing:**")
                st.write("- Text is normalized by expanding contractions, removing special characters, and standardizing spacing")

            # Add a progress bar for a nice visual touch
            # Convert to Python float to prevent Streamlit float32 error
            st.progress(float(predicted_score) / 5.0)

            # Provide a simple interpretation
            if predicted_score > 4.0:
                st.success("Excellent! The answer is semantically very close to the reference.")
            elif predicted_score > 2.5:
                st.info("Good. The answer captures the main concepts of the reference.")
            else:
                st.warning("Needs Improvement. The answer is missing key concepts or differs significantly from the reference.")
else:
    st.error("Model loading failed. The application cannot proceed.")
