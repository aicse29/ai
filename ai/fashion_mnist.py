import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.datasets import fashion_mnist  # CHANGE: use fashion_mnist

dataset_name = 'fashion_mnist'  # CHANGE

def main():
    # ---------------- Build CNN Model ----------------
    model = build_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # ---------------- Load Dataset ----------------
    (train_X, train_Y), (test_X, test_Y) = fashion_mnist.load_data()  # CHANGE

    # ---------------- Reshape & Normalize ----------------
    train_X = train_X.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    test_X = test_X.reshape(-1, 28, 28, 1).astype('float32') / 255.0

    # ---------------- Split Validation Data ----------------
    (train_X, train_Y), (val_X, val_Y) = validation_data(train_X, train_Y)

    # ---------------- Train Model ----------------
    model, history = train_with_validation_data(model, train_X, train_Y, val_X, val_Y)

    # ---------------- Evaluate Model ----------------
    loss, accuracy = model.evaluate(test_X, test_Y)
    print(f"Test Accuracy: {accuracy * 100:.2f}% | Test Loss: {loss:.4f}")

    # ---------------- Plot History ----------------
    plot_history(history)

    # ---------------- Prediction Visualizations ----------------
    prediction_grid(model, test_X, test_Y)
    prediction_condition_wise(model, test_X, test_Y)

    # ---------------- Save Model ----------------
    model_path = f"{dataset_name}_cnn_model_{accuracy:.3f}.h5"
    model.save(model_path)


# ---------------- Build CNN Model ----------------
def build_model():
    inputs = Input(shape=(28,28,1))  # same as MNIST
    x = Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = MaxPooling2D((2,2))(x)
    x = Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2,2))(x)
    x = Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2,2))(x)
    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    outputs = Dense(10, activation='softmax')(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.summary()
    return model

# ---------------- Rest of the code (validation, training, plotting, prediction) stays the same ----------------