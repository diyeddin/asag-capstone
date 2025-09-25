import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader

class SbertFinetuner:
    """
    Handles the fine-tuning of a Sentence-BERT model on a similarity task.
    """
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def tune(self, train_df: pd.DataFrame, val_df: pd.DataFrame, output_path: str,
             epochs: int, batch_size: int, warmup_steps: int) -> SentenceTransformer:
        """Fine-tunes the SBERT model and saves the best version."""
        
        # 1. Prepare data
        train_examples = [InputExample(texts=[row['student_answer'], row['reference_answer']], label=row['normalized_score']) for _, row in train_df.iterrows()]
        val_examples = [InputExample(texts=[row['student_answer'], row['reference_answer']], label=row['normalized_score']) for _, row in val_df.iterrows()]

        # 2. Define loss and evaluator
        train_loss = losses.CosineSimilarityLoss(model=self.model)
        evaluator = EmbeddingSimilarityEvaluator.from_input_examples(val_examples, name='sts-val')
        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)

        # 3. Fine-tune
        print(f"Starting fine-tuning of '{self.model.model_name}'...")
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            evaluator=evaluator,
            epochs=epochs,
            warmup_steps=warmup_steps,
            output_path=output_path,
            save_best_model=True,
            evaluation_steps=250
        )
        print(f"Fine-tuning complete. Best model saved to '{output_path}'.")
        # The self.model object is now the best model.
        return self.model