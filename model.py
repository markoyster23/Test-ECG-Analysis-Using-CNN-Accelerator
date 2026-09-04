"""
model.py
--------
ECG-ResViT: a hybrid CNN + Vision Transformer architecture for 1D ECG
signal classification.

Pipeline (matches the architecture described in the project report):
    Raw ECG Signal
        -> CNN Feature Extractor (Residual Blocks + Dilated Convolutions)
        -> Vision Transformer (Positional Encoding + Multi-Head Self-Attention
           + Feed-Forward Network)
        -> Classification Head (Dense + GAP + Softmax)
        -> ARR / CHF / NSR
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model


# --------------------------------------------------------------------------
# CNN feature extractor: residual blocks with dilated convolutions
# --------------------------------------------------------------------------
def residual_dilated_block(x, filters, kernel_size=7, dilation_rate=1, dropout=0.2):
    shortcut = x
    y = layers.Conv1D(filters, kernel_size, padding="same",
                       dilation_rate=dilation_rate)(x)
    y = layers.LayerNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Dropout(dropout)(y)
    y = layers.Conv1D(filters, kernel_size, padding="same",
                       dilation_rate=dilation_rate)(y)
    y = layers.LayerNormalization()(y)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same")(shortcut)

    out = layers.Add()([shortcut, y])
    out = layers.Activation("relu")(out)
    return out


def cnn_feature_extractor(x, base_filters=32, dropout=0.2):
    # Progressive downsampling + widening, with increasing dilation to
    # grow the receptive field over the long 1D ECG sequence.
    x = layers.Conv1D(base_filters, 7, padding="same")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)

    for i, dilation in enumerate([1, 2, 4, 8]):
        filters = base_filters * (2 ** min(i, 2))
        x = residual_dilated_block(x, filters, dilation_rate=dilation, dropout=dropout)
        x = layers.MaxPooling1D(pool_size=2)(x)

    return x  # (batch, reduced_seq_len, channels)


# --------------------------------------------------------------------------
# Vision Transformer stage: positional encoding + multi-head self-attention
# --------------------------------------------------------------------------
def sinusoidal_positional_encoding(seq_len, d_model):
    positions = np.arange(seq_len)[:, np.newaxis]
    dims = np.arange(d_model)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (dims // 2)) / np.float32(d_model))
    angle_rads = positions * angle_rates
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)


def transformer_encoder_block(x, num_heads=4, ff_dim=128, dropout=0.1):
    d_model = x.shape[-1]
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads
    )(x, x)
    attn_out = layers.Dropout(dropout)(attn_out)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)

    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(d_model)(ff)
    ff = layers.Dropout(dropout)(ff)
    x = layers.LayerNormalization(epsilon=1e-6)(x + ff)
    return x


def vision_transformer(x, num_layers=2, num_heads=4, ff_dim=128, dropout=0.1):
    seq_len, d_model = x.shape[1], x.shape[2]
    pos_encoding = sinusoidal_positional_encoding(seq_len, d_model)
    x = x + pos_encoding

    for _ in range(num_layers):
        x = transformer_encoder_block(x, num_heads=num_heads, ff_dim=ff_dim, dropout=dropout)
    return x


# --------------------------------------------------------------------------
# Full model
# --------------------------------------------------------------------------
def build_cnn_vit_model(input_shape, num_classes=3, base_filters=32,
                         num_transformer_layers=2, num_heads=4,
                         ff_dim=128, dropout=0.3):
    inputs = layers.Input(shape=input_shape)

    x = cnn_feature_extractor(inputs, base_filters=base_filters, dropout=dropout)
    x = vision_transformer(x, num_layers=num_transformer_layers,
                            num_heads=num_heads, ff_dim=ff_dim, dropout=dropout)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return Model(inputs, outputs, name="ECG_ResViT")


if __name__ == "__main__":
    m = build_cnn_vit_model((4096, 1), num_classes=3)
    m.summary()
