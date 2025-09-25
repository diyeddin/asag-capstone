# file: config.py

# --- File Paths ---
DATA_PATH = "/content/drive/MyDrive/Colab Notebooks/data/mohler/raw/"
SCORES_PATH = "/content/drive/MyDrive/Colab Notebooks/data/mohler/scores/"
QUESTIONS_FILE = f"{DATA_PATH}/questions"
ANSWERS_FILE = f"{DATA_PATH}/answers"

# --- Model & Training Parameters ---
# Stage 1: SBERT Fine-Tuning
SBERT_MODEL_NAME = 'sentence-t5-base'
FINETUNED_SBERT_OUTPUT_PATH = './fine_tuned_st5_base_best'
FINETUNE_EPOCHS = 1
FINETUNE_BATCH_SIZE = 8
FINETUNE_WARMUP_STEPS = 100

# Stage 2: Keras Head Training
KERAS_BATCH_SIZE = 32
KERAS_EPOCHS = 100
BEST_REGRESSION_MODEL_PATH = 'best_regression_model.keras'
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01

# --- Data Parameters ---
TEST_SIZE = 0.2
RANDOM_STATE = 42