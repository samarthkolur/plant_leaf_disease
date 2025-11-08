
import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
import os
import random

# Function to load and preprocess data
@st.cache_resource
def load_data():
    data_dir = 'data'
    categories = sorted(os.listdir(data_dir))
    img_size = 128
    data = []
    labels = []

    for category in categories:
        path = os.path.join(data_dir, category)
        class_num = categories.index(category)
        images = os.listdir(path)
        selected_images = random.sample(images, min(len(images), 50))
        for img in selected_images:
            try:
                img_array = cv2.imread(os.path.join(path, img))
                new_array = cv2.resize(img_array, (img_size, img_size))
                data.append(new_array)
                labels.append(class_num)
            except Exception as e:
                pass
    
    return np.array(data), np.array(labels), categories

# Function to create and train the model
@st.cache_resource
def train_model(x_train, y_train):
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=x_train.shape[1:]),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dense(len(np.unique(y_train)), activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(x_train, y_train, epochs=10, batch_size=32, validation_split=0.2)
    return model

# Main app
def main():
    st.title("Plant Leaf Disease Detection")

    # Load data and train model
    data, labels, categories = load_data()
    x_train = data / 255.0
    y_train = labels
    
    model = train_model(x_train, y_train)

    # File uploader
    uploaded_file = st.file_uploader("Choose an image...", type="jpg")

    if uploaded_file is not None:
        # Preprocess the uploaded image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        img = cv2.resize(img, (128, 128))
        img = np.expand_dims(img, axis=0)
        img = img / 255.0

        # Make prediction
        prediction = model.predict(img)
        predicted_class = categories[np.argmax(prediction)]

        # Display the uploaded image and prediction
        st.image(uploaded_file, caption='Uploaded Image.', use_column_width=True)
        st.write(f"**Prediction:** {predicted_class}")

if __name__ == '__main__':
    main()
