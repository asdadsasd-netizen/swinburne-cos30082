import tensorflow as tf
from tensorflow.keras import datasets, layers, models, regularizers
from tensorflow.keras.optimizers import SGD, Adam
from tensorflow.keras.callbacks import EarlyStopping 
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt

#download Cifar10 dataset
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

# Normalize pixel values to be between 0 and 1
train_images = train_images.astype("float32") / 255.0
test_images = test_images.astype("float32") / 255.0

# One-hot encode the labels => turn label name into number 
train_labels = tf.keras.utils.to_categorical(train_labels, 10)
test_labels = tf.keras.utils.to_categorical(test_labels, 10)

#early stopping implementation
early_stopping = EarlyStopping( #implement early stopping 
    monitor='val_accuracy',  # Metric to this value , if the value decrement then halt
    patience=7,              # condition for this method to activate 
    restore_best_weights=True # Restore weights from the best epoch
)

# Initialize the model
model = models.Sequential()

# First Convolutional Layer
model.add(layers.Conv2D(32, (3, 3), activation='relu', 
                        kernel_regularizer=regularizers.l2(0.0001), input_shape=(32, 32, 3))) #(15/15)
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Dropout(0.27))

# Second Convolutional Layer
model.add(layers.Conv2D(64, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(0.0001)))#(3/3)
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.BatchNormalization())
model.add(layers.Dropout(0.27))

# Third Convolutional Layer
model.add(layers.Conv2D(128, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(0.0001)))#(2/2)
model.add(layers.BatchNormalization())
#model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Dropout(0.27))

# Fourth Convolutional Layer
model.add(layers.Conv2D(256, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(0.0001)))#(1/1)
model.add(layers.BatchNormalization())
model.add(layers.Dropout(0.27))

# Flatten the output
model.add(layers.Flatten()) 


# 2 FC for learning hard pattern
model.add(layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.0001)))
model.add(layers.BatchNormalization())
model.add(layers.Dropout(0.5))

model.add(layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.0001)))
model.add(layers.BatchNormalization())
model.add(layers.Dropout(0.5))


# Output layer 
model.add(layers.Dense(10, activation='softmax'))


# Compile the model
model.compile(optimizer=Adam(learning_rate = 0.0001, weight_decay = 0.0001, beta_1=0.9, beta_2=0.999), # i try adjusting beta value but it's seem more inconsistent
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(train_images, train_labels, batch_size=32,  epochs=50, validation_split=0.2, callbacks = [early_stopping])

# Evaluate the model           
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f'Test accuracy: {test_acc:.4f}')

# List of image file names
image_files = ['dog.png', 'cat.png', 'bird.png']

# CIFAR-10 class mapping
class_mapping = {
    0: 'Airplane',
    1: 'Automobile',
    2: 'Bird',
    3: 'Cat',
    4: 'Deer',
    5: 'Dog',
    6: 'Frog',
    7: 'Horse',
    8: 'Ship',
    9: 'Truck'
}

# load and preprocess images methods
def load_and_preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(32, 32))  # Resize to 32x32
    img_array = image.img_to_array(img)  # Convert to array
    img_array = img_array / 255.0 
    return np.expand_dims(img_array, axis=0)  

# Prepare to collect predictions
predictions = []

for img_file in image_files:
    img = load_and_preprocess_image(img_file)
    preds = model.predict(img)  # Make prediction
    predictions.append(preds) # append prediction array

# Display prediction array as results
for i, img_file in enumerate(image_files):
    plt.imshow(image.load_img(img_file))
    predicted_class_id = np.argmax(predictions[i])
    predicted_class_name = class_mapping[predicted_class_id]  # Get class name
    plt.title(f'Predicted Class: {predicted_class_name}')  # Show predicted class name
    plt.axis('off')
    plt.show()