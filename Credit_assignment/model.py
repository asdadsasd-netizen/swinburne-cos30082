#tool
import os
import zipfile
import pandas as pd
import cv2
import numpy as np

#tensorflow keras
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import datasets, layers, models, regularizers
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Flatten, Dense, Dropout, BatchNormalization, Conv2DTranspose, Concatenate, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model



# Load preprocessed data
train_images = np.load('preprocessed_data/train_images.npy')
train_labels = np.load('preprocessed_data/train_labels.npy')
test_images = np.load('preprocessed_data/test_images.npy')
test_labels = np.load('preprocessed_data/test_labels.npy')

# Input size
input_shape = (224, 224, 3)

# Early stopping implementation
early_stopping = EarlyStopping(  # Implement early stopping
    monitor='val_accuracy',      # Metric to monitor; if it decreases, training halts
    patience=7,                  # Number of epochs to wait before stopping
    restore_best_weights=True    # Restore weights from the best epoch
)

# Define the input layer
inputs = Input(shape=input_shape)

# Load ResNet50 without the top layers
base_model = ResNet50(include_top=False, weights="imagenet", input_tensor=inputs)

# Extract multi-scale features
# conv2_block3_out: 112x112x256
# conv3_block4_out: 56x56x512
# conv4_block6_out: 28x28x1024
features_112 = base_model.get_layer("conv2_block3_out").output  # 112x112
features_56 = base_model.get_layer("conv3_block4_out").output  # 56x56
features_28 = base_model.get_layer("conv4_block6_out").output  # 28x28

# Downsample 112x112 to 56x56
features_112_downsampled = Conv2D(256, kernel_size=3, strides=2, activation="relu", padding="same")(features_112)  # 112x112 -> 56x56

# Upsample 28x28 to 56x56
features_28_upsampled = Conv2DTranspose(512, kernel_size=3, strides=2, padding="same")(features_28)  # 28x28 -> 56x56

# Concatenate all features at 56x56 resolution
multi_scale_features = Concatenate()([features_112_downsampled, features_56, features_28_upsampled])

# Add a convolutional block for feature refinement
refined_features = Conv2D(512, kernel_size=3, activation="relu", padding="same")(multi_scale_features)

# Downsample to 28x28
downsampled_features = Conv2D(256, kernel_size=3, strides=2, activation="relu", padding="same")(refined_features)  # 56x56 -> 28x28

# Global Average Pooling and Classification layer
pooled_features = GlobalAveragePooling2D()(downsampled_features)
outputs = Dense(200, activation="softmax")(pooled_features)  # 200 classes for CUB-200

# Create the model
model = Model(inputs=inputs, outputs=outputs)



# Compile the model
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# Summary of the model
model.summary()

# Train the model with early stopping
history = model.fit(
    train_images, train_labels,
    validation_data=(test_images, test_labels),
    epochs=20,
    batch_size=32,
    callbacks=[early_stopping]
)
