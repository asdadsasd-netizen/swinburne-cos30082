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
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import SGD, Adam, RMSprop, Adagrad


# Check if preprocessed data already exists
if os.path.exists('preprocessed_data/train_images.npy') and os.path.exists('preprocessed_data/train_labels.npy') and os.path.exists('preprocessed_data/test_images.npy') and os.path.exists('preprocessed_data/test_labels.npy'):
    print("Loading preprocessed data...")
    train_images = np.load('preprocessed_data/train_images.npy')
    train_labels = np.load('preprocessed_data/train_labels.npy')
    test_images = np.load('preprocessed_data/test_images.npy')
    test_labels = np.load('preprocessed_data/test_labels.npy')
else:
    print("Extracting and preprocessing data...")   # Save preprocessed data
    os.makedirs('preprocessed_data', exist_ok=True)
    np.save('preprocessed_data/train_images.npy', train_images)
    np.save('preprocessed_data/train_labels.npy', train_labels)
    np.save('preprocessed_data/test_images.npy', test_images)
    np.save('preprocessed_data/test_labels.npy', test_labels)
    
# Paths to the zip files
train_zip_path = 'Train.zip'
test_zip_path = 'Test.zip'

# Extracting the zip files
with zipfile.ZipFile(train_zip_path, 'r') as zip_ref:
    zip_ref.extractall('train_data')
with zipfile.ZipFile(test_zip_path, 'r') as zip_ref:
    zip_ref.extractall('test_data')

print("Files extracted successfully!")

# Load annotations
train_anon = pd.read_csv('train.txt', sep=' ', header=None, names=['image', 'label'])
test_anon = pd.read_csv('test.txt', sep=' ', header=None, names=['image', 'label'])
# Check number of images
train_path = 'train_data/train'
test_path = 'test_data/test'

# Initiate Parameters 
SIZE = 224  # resize to 224 x 224
CLASSES = 200  # number of class

# Preprocessing image
def preprocess_image(image_path):
    image = cv2.imread(image_path) #load
    if image is None:
        print(f"Loading failed : {image_path}")
        return None
    # Resize image
    image = cv2.resize(image, (SIZE, SIZE))
    
    # Normalize pixel values
    image = image / 255.0
    return image

# Load and preprocess training data
train_images = []
train_labels = []

for i, row in train_anon.iterrows():
    img_path = os.path.join(train_path, row['image'])
    preprocessed_img = preprocess_image(img_path)
    if preprocessed_img is not None:  # Only append valid images
        train_images.append(preprocessed_img)
        train_labels.append(row['label'])

# Convert train data to numpy arrays and one-hot encode labels
train_images = np.array(train_images)
train_labels = np.array(train_labels).astype(int)  # Ensure integer labels
train_labels = to_categorical(train_labels, num_classes=CLASSES)  # One-hot encode

print(f"Training data shape: {train_images.shape}")
print(f"Training labels shape: {train_labels.shape}")

# Preprocessing test data
test_images = []
test_labels = []

for i, row in test_anon.iterrows():
    img_path = os.path.join(test_path, row['image'])
    preprocessed_img = preprocess_image(img_path)
    if preprocessed_img is not None:  # Only append valid images
        test_images.append(preprocessed_img)
        test_labels.append(row['label'])

# Convert test data to numpy arrays and one-hot encode labels
test_images = np.array(test_images)
test_labels = np.array(test_labels).astype(int)  # Ensure integer labels
test_labels = to_categorical(test_labels, num_classes=CLASSES)  # One-hot encode

print(f"Testing data shape: {test_images.shape}")
print(f"Testing labels shape: {test_labels.shape}")

# Normalize pixel values to be between 0 and 1
train_images = train_images.astype("float32") / 255.0
test_images = test_images.astype("float32") / 255.0


print("Train images shape:", train_images.shape)
print("Train labels shape:", train_labels.shape)
print("Test images shape:", test_images.shape)
print("Test labels shape:", test_labels.shape)

   # Save preprocessed data
os.makedirs('preprocessed_data', exist_ok=True)
np.save('preprocessed_data/train_images.npy', train_images)
np.save('preprocessed_data/train_labels.npy', train_labels)
np.save('preprocessed_data/test_images.npy', test_images)
np.save('preprocessed_data/test_labels.npy', test_labels)