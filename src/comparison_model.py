import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Lambda, Concatenate, Dropout
from tensorflow.keras.models import Model

# This decorator is crucial for saving/loading a model with a custom Lambda layer.
@tf.keras.saving.register_keras_serializable()
def absolute_difference(vectors):
    """Calculates the element-wise absolute difference between two vectors."""
    return tf.abs(vectors[0] - vectors[1])

class ComparisonModelBuilder:
    """
    Builds the Keras model for comparing sentence embeddings and predicting a score.
    """
    def __init__(self, learning_rate: float, weight_decay: float):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

    def build_model(self, input_shape: int, model_type: str = 'regression', num_classes: int = None):
        """
        Builds and compiles the Keras model.

        Args:
            input_shape (int): The dimension of the input embeddings.
            model_type (str): Either 'regression' or 'classification'.
            num_classes (int): Required if model_type is 'classification'.

        Returns:
            A compiled Keras Model.
        """
        student_input = Input(shape=(input_shape,), name="student_embedding")
        reference_input = Input(shape=(input_shape,), name="reference_embedding")

        # Comparison layers
        diff = Lambda(absolute_difference)([student_input, reference_input])
        concatenated = Concatenate()([student_input, reference_input, diff])

        # Dense head
        x = Dropout(0.4)(concatenated)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.4)(x)
        x = Dense(64, activation='relu')(x)

        if model_type == 'regression':
            output = Dense(1, activation='sigmoid', name='output_score')(x)
            loss = 'mean_squared_error'
            metrics = ['mean_absolute_error']
        elif model_type == 'classification':
            if not num_classes:
                raise ValueError("num_classes must be provided for a classification model.")
            output = Dense(num_classes, activation='softmax', name='output_probs')(x)
            loss = 'categorical_crossentropy'
            metrics = ['accuracy']
        else:
            raise ValueError("model_type must be 'regression' or 'classification'.")
        
        model = Model(inputs=[student_input, reference_input], outputs=output)
        
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=self.learning_rate, 
            weight_decay=self.weight_decay
        )
        
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        return model