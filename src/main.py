import os
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Import our custom classes and config
import config
from data_loader import MohlerDataLoader
from preprocessor import TextPreprocessor
from sbert_finetuner import SbertFinetuner
from comparison_model import ComparisonModelBuilder
from evaluator import ModelEvaluator

def main():
    """Main pipeline script for training and evaluating the AAG model."""

    # --- 1. Load and Preprocess Data ---
    loader = MohlerDataLoader(
        data_path=config.DATA_PATH,
        scores_path=config.SCORES_PATH,
        questions_file=config.QUESTIONS_FILE,
        answers_file=config.ANSWERS_FILE
    )
    df = loader.get_structured_dataframe()

    preprocessor = TextPreprocessor()
    df = preprocessor.process_dataframe(df)

    # --- 2. Split Data ---
    train_df, val_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )
    print(f"Data split into {len(train_df)} training and {len(val_df)} validation samples.")

    # --- 3. STAGE 1: Fine-Tune SBERT ---
    finetuner = SbertFinetuner(model_name=config.SBERT_MODEL_NAME)
    expert_sbert_model = finetuner.tune(
        train_df=train_df,
        val_df=val_df,
        output_path=config.FINETUNED_SBERT_OUTPUT_PATH,
        epochs=config.FINETUNE_EPOCHS,
        batch_size=config.FINETUNE_BATCH_SIZE,
        warmup_steps=config.FINETUNE_WARMUP_STEPS
    )

    # --- 4. Generate Embeddings for Stage 2 ---
    print("\nEncoding sentences with the fine-tuned expert model...")
    train_student_embeds = expert_sbert_model.encode(train_df['student_answer'].tolist())
    train_reference_embeds = expert_sbert_model.encode(train_df['reference_answer'].tolist())
    val_student_embeds = expert_sbert_model.encode(val_df['student_answer'].tolist())
    val_reference_embeds = expert_sbert_model.encode(val_df['reference_answer'].tolist())

    # --- 5. STAGE 2: Build and Train Keras Head ---
    builder = ComparisonModelBuilder(
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    embedding_dim = train_student_embeds.shape[1]
    regression_model = builder.build_model(input_shape=embedding_dim, model_type='regression')
    regression_model.summary()
    
    # Callbacks for robust training
    checkpoint_callback = ModelCheckpoint(
        filepath=config.BEST_REGRESSION_MODEL_PATH,
        save_weights_only=False,
        monitor='val_loss',
        mode='min',
        save_best_only=True,
        verbose=1
    )
    early_stopping_callback = EarlyStopping(monitor='val_loss', patience=10, verbose=1, restore_best_weights=True)

    print("\nTraining the final regression head...")
    history = regression_model.fit(
        [train_student_embeds, train_reference_embeds],
        train_df['normalized_score'].values,
        validation_data=([val_student_embeds, val_reference_embeds], val_df['normalized_score'].values),
        epochs=config.KERAS_EPOCHS,
        batch_size=config.KERAS_BATCH_SIZE,
        callbacks=[checkpoint_callback, early_stopping_callback]
    )

    # --- 6. Final Evaluation ---
    print("\n--- Loading best model for Final Evaluation ---")
    best_model = tf.keras.models.load_model(config.BEST_REGRESSION_MODEL_PATH)
    
    predictions_normalized = best_model.predict([val_student_embeds, val_reference_embeds]).flatten()
    predictions_denormalized = predictions_normalized * 5.0
    actual_scores = val_df['score'].values

    evaluator = ModelEvaluator(
        history=history,
        actual_scores=actual_scores,
        predicted_scores=predictions_denormalized,
        val_df=val_df
    )
    
    evaluator.calculate_and_print_metrics()
    evaluator.plot_training_history()
    evaluator.plot_prediction_quality()
    evaluator.show_worst_predictions(n=5)


if __name__ == '__main__':
    main()