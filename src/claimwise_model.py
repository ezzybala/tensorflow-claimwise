
import tensorflow as tf


def build_model(input_dim):
    """
    Build the ClaimWise neural network architecture.

    Args:
        input_dim: Number of features after preprocessing.
    """

    inputs = tf.keras.Input(
        shape=(input_dim,),
        name="claim_features"
    )

    x = tf.keras.layers.Dense(
        128,
        activation="relu"
    )(inputs)

    x = tf.keras.layers.Dropout(0.2)(x)

    x = tf.keras.layers.Dense(
        64,
        activation="relu"
    )(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="linear",
        name="claim_severity"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="claimwise_regressor"
    )

    return model


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mae",
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
            tf.keras.metrics.RootMeanSquaredError(name="rmse")
        ]
    )

    return model
