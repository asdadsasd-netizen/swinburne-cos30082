import matplotlib.pyplot as plt
import numpy as np
import os
import random
import tensorflow as tf
from pathlib import Path
from tensorflow.keras import applications
from tensorflow.keras import layers
from tensorflow.keras import losses
from tensorflow.keras import optimizers
from tensorflow.keras import metrics
from tensorflow.keras import Model
from tensorflow.keras.applications import resnet
import zipfile 

target_shape = (200, 200)

cache_dir = Path(Path.cwd())
anchor_images_path = cache_dir / "left.zip"
positive_images_path = cache_dir / "right.zip"

def unzip_file(zip_path, destination):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        extraction_path = destination / zip_path.stem  # Extract to a folder named after the ZIP file
        zip_ref.extractall(extraction_path)
        return extraction_path

# Unzip the left and right zip files
anchor_images_dir = unzip_file(anchor_images_path, cache_dir)  # Extracted folder path
positive_images_dir = unzip_file(positive_images_path, cache_dir)  # Extracted folder path

def preprocess_image(filename):
    """
    Load the specified file as a JPEG image, preprocess it and
    resize it to the target shape.
    """

    image_string = tf.io.read_file(filename)
    image = tf.image.decode_jpeg(image_string, channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, target_shape)
    return image


def preprocess_triplets(anchor, positive, negative):
    """
    Given the filenames corresponding to the three images, load and
    preprocess them.
    """

    return (
        preprocess_image(anchor),
        preprocess_image(positive),
        preprocess_image(negative),
    )

# Load images from the extracted directories
anchor_images = sorted(
    [str(anchor_images_dir / f) for f in os.listdir(anchor_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
)

positive_images = sorted(
    [str(positive_images_dir / f) for f in os.listdir(positive_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
)

image_count = len(anchor_images)

# Create TensorFlow datasets
anchor_dataset = tf.data.Dataset.from_tensor_slices(anchor_images)
positive_dataset = tf.data.Dataset.from_tensor_slices(positive_images)

# To generate the list of negative images, let's randomize the list of
# available images and concatenate them together.
rng = np.random.RandomState(seed=42)
rng.shuffle(anchor_images)
rng.shuffle(positive_images)

negative_images = anchor_images + positive_images
np.random.RandomState(seed=32).shuffle(negative_images)

negative_dataset = tf.data.Dataset.from_tensor_slices(negative_images)
negative_dataset = negative_dataset.shuffle(buffer_size=4096)

dataset = tf.data.Dataset.zip((anchor_dataset, positive_dataset, negative_dataset))
dataset = dataset.shuffle(buffer_size=1024)
dataset = dataset.map(preprocess_triplets)

# Split dataset into train and validation
train_dataset = dataset.take(round(image_count * 0.8))
val_dataset = dataset.skip(round(image_count * 0.8))

train_dataset = train_dataset.batch(32, drop_remainder=False)
train_dataset = train_dataset.prefetch(8)

val_dataset = val_dataset.batch(32, drop_remainder=False)
val_dataset = val_dataset.prefetch(8)



def visualize(anchor, positive, negative):
    """Visualize a few triplets from the supplied batches."""

    def show(ax, image):
        ax.imshow(image)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

    fig = plt.figure(figsize=(9, 9))

    axs = fig.subplots(3, 3)
    for i in range(3):
        show(axs[i, 0], anchor[i])
        show(axs[i, 1], positive[i])
        show(axs[i, 2], negative[i])


visualize(*list(train_dataset.take(1).as_numpy_iterator())[0])

base_cnn = resnet.ResNet50(
    weights="imagenet", input_shape=target_shape + (3,), include_top=False
)

flatten = layers.Flatten()(base_cnn.output)
dense1 = layers.Dense(512, activation="relu")(flatten)
dense1 = layers.BatchNormalization()(dense1)
dense2 = layers.Dense(256, activation="relu")(dense1)
dense2 = layers.BatchNormalization()(dense2)
output = layers.Dense(256)(dense2)

embedding = Model(base_cnn.input, output, name="Embedding")

trainable = False
for layer in base_cnn.layers:
    if layer.name == "conv5_block1_out":
        trainable = True
    layer.trainable = trainable
    
class DistanceLayer(layers.Layer):
    """
    This layer is responsible for computing the distance between the anchor
    embedding and the positive embedding, and the anchor embedding and the
    negative embedding.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, anchor, positive, negative):
        ap_distance = tf.reduce_sum(tf.square(anchor - positive), -1)
        an_distance = tf.reduce_sum(tf.square(anchor - negative), -1)
        return (ap_distance, an_distance)


anchor_input = layers.Input(name="anchor", shape=target_shape + (3,))
positive_input = layers.Input(name="positive", shape=target_shape + (3,))
negative_input = layers.Input(name="negative", shape=target_shape + (3,))

distances = DistanceLayer()(
    embedding(resnet.preprocess_input(anchor_input)),
    embedding(resnet.preprocess_input(positive_input)),
    embedding(resnet.preprocess_input(negative_input)),
)

siamese_network = Model(
    inputs=[anchor_input, positive_input, negative_input], outputs=distances
)


class SiameseModel(Model):
    """The Siamese Network model with a custom training and testing loops.

    Computes the triplet loss using the three embeddings produced by the
    Siamese Network.

    The triplet loss is defined as:
       L(A, P, N) = max(‖f(A) - f(P)‖² - ‖f(A) - f(N)‖² + margin, 0)
    """

    def __init__(self, siamese_network, margin=0.5):
        super(SiameseModel, self).__init__()
        self.siamese_network = siamese_network
        self.margin = margin
        self.loss_tracker = metrics.Mean(name="loss")

    def call(self, inputs):
        return self.siamese_network(inputs)

    def train_step(self, data):
        # GradientTape is a context manager that records every operation that
        # you do inside. We are using it here to compute the loss so we can get
        # the gradients and apply them using the optimizer specified in
        # `compile()`.
        with tf.GradientTape() as tape:
            loss = self._compute_loss(data)

        # Storing the gradients of the loss function with respect to the
        # weights/parameters.
        gradients = tape.gradient(loss, self.siamese_network.trainable_weights)

        # Applying the gradients on the model using the specified optimizer
        self.optimizer.apply_gradients(
            zip(gradients, self.siamese_network.trainable_weights)
        )

        # Let's update and return the training loss metric.
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    def test_step(self, data):
        loss = self._compute_loss(data)

        # Let's update and return the loss metric.
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    def _compute_loss(self, data):
        # The output of the network is a tuple containing the distances
        # between the anchor and the positive example, and the anchor and
        # the negative example.
        ap_distance, an_distance = self.siamese_network(data)

        # Computing the Triplet Loss by subtracting both distances and
        # making sure we don't get a negative value.
        loss = ap_distance - an_distance
        loss = tf.maximum(loss + self.margin, 0.0)
        return loss

    @property
    def metrics(self):
        # We need to list our metrics here so the `reset_states()` can be
        # called automatically.
        return [self.loss_tracker]

siamese_model = SiameseModel(siamese_network)
siamese_model.compile(optimizer=optimizers.Adam(0.0001))
siamese_model.fit(train_dataset, epochs=10, validation_data=val_dataset)

# Save the model
siamese_model.save("siamese_model.h5")

# Define paths to the folders
test_face_path = "test_face"  # Replace with actual path
test_face_1_path = "test_face_1"  # Replace with actual path

# Load file paths for the images
test_face_images = sorted(
    [os.path.join(test_face_path, f) for f in os.listdir(test_face_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
)

test_face_1_images = sorted(
    [os.path.join(test_face_1_path, f) for f in os.listdir(test_face_1_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
)

# Ensure `test_face_1` contains two images for each prediction (positive and negative)
assert len(test_face_1_images) == 2 * len(test_face_images), "Mismatch: test_face_1 must have 2 images (positive & negative) per anchor."

# Preprocess the images
def preprocess_images(image_paths):
    return [preprocess_test_image(path) for path in image_paths]

# Process anchor images (from test_face)
anchor_images = preprocess_images(test_face_images)

# Process positive and negative images (from test_face_1)
positive_images = preprocess_images(test_face_1_images[::2])  # Assume every other image is positive
negative_images = preprocess_images(test_face_1_images[1::2])  # Assume the rest are negative

# Iterate through each anchor, positive, and negative triplet
for i, anchor_image in enumerate(anchor_images):
    positive_image = positive_images[i]  # Corresponding positive image
    negative_image = negative_images[i]  # Corresponding negative image

    # Predict distances
    ap_distance, an_distance = siamese_model.predict([anchor_image, positive_image, negative_image])

    # Print the results
    print(f"Prediction for Anchor Image {i + 1}:")
    print(f"  Anchor-Positive Distance: {ap_distance[0]:.4f}")
    print(f"  Anchor-Negative Distance: {an_distance[0]:.4f}")

    # Determine which image is closer to the anchor
    if ap_distance < an_distance:
        print(f"  Result: Positive image is closer to the anchor.")
    else:
        print(f"  Result: Negative image is closer to the anchor.")
    print("-" * 50)

def visualize_prediction(anchor, positive, negative, ap_distance, an_distance):
    """
    Visualize the anchor, positive, and negative images along with the distances.
    """
    def show(ax, img, title):
        ax.imshow(tf.squeeze(img))  # Remove batch dimension for display
        ax.axis("off")
        ax.set_title(title)

    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    show(axs[0], anchor, "Anchor")
    show(axs[1], positive, f"Positive\nDistance: {ap_distance[0]:.4f}")
    show(axs[2], negative, f"Negative\nDistance: {an_distance[0]:.4f}")
    plt.show()

# Visualize predictions for each triplet
for i, anchor_image in enumerate(anchor_images):
    positive_image = positive_images[i]
    negative_image = negative_images[i]

    ap_distance, an_distance = siamese_model.predict([anchor_image, positive_image, negative_image])
    visualize_prediction(anchor_image, positive_image, negative_image, ap_distance, an_distance)