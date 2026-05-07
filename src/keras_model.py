import tensorflow as tf
from tensorflow import keras


def build_keras_dqn(input_dim, n_actions, hidden=128):
    inputs = keras.Input(shape=(input_dim,))
    x = keras.layers.Dense(hidden, activation='relu')(inputs)
    x = keras.layers.Dense(hidden, activation='relu')(x)
    outputs = keras.layers.Dense(n_actions)(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
    return model


def build_keras_dueling(input_dim, n_actions, hidden=128):
    inputs = keras.Input(shape=(input_dim,))
    x = keras.layers.Dense(hidden, activation='relu')(inputs)
    f = keras.layers.Dense(hidden, activation='relu')(x)
    v = keras.layers.Dense(1)(f)
    a = keras.layers.Dense(n_actions)(f)
    q = v + (a - tf.reduce_mean(a, axis=1, keepdims=True))
    model = keras.Model(inputs=inputs, outputs=q)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
    return model
