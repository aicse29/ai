import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.datasets import cifar10  # CHANGE: use cifar10

dataset_name = 'cifar10'
class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']
def main():
    # ---------------- Build CNN Model ----------------
    model = build_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # ---------------- Load Dataset ----------------
    (train_X, train_Y), (test_X, test_Y) = cifar10.load_data()  # CHANGE
    train_Y = train_Y.flatten()  # CHANGE: flatten labels
    test_Y = test_Y.flatten()    # CHANGE

    # ---------------- Normalize ----------------
    train_X = train_X.astype('float32') / 255.0  # CHANGE: no reshape needed
    test_X = test_X.astype('float32') / 255.0   # CHANGE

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
    inputs = Input(shape=(32,32,3))  # CHANGE: input shape for CIFAR-10
    x = Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = MaxPooling2D((2,2))(x)
    x = Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2,2))(x)
    x = Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2,2))(x)
    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(10, activation='softmax')(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.summary()
    return model

# ---------------- The rest of the code stays the same ----------------
# validation_data, train_with_validation_data, plot_history,
# prediction_grid, prediction_condition_wise
# No changes needed for CIFAR-10

# ---------------- Training with Validation ----------------
def train_with_validation_data(model, train_X, train_Y, val_X, val_Y):
    epochs = 10
    history = model.fit(train_X, train_Y, validation_data=(val_X, val_Y),
                        epochs=epochs, batch_size=32)
    return model, history


# ---------------- Validation Split ----------------
def validation_data(train_X, train_Y):
    val_split = 0.1
    val_n = int(len(train_X) * val_split)
    train_n = len(train_X) - val_n
    trainX, trainY = train_X[:train_n], train_Y[:train_n]
    valX, valY = train_X[train_n:], train_Y[train_n:]
    print(f"Training set: {trainX.shape}, Validation set: {valX.shape}")
    return (trainX, trainY), (valX, valY)


# ---------------- Plot History ----------------
def plot_history(history):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------- Prediction Grid ----------------
def prediction_grid(model, test_X, test_Y):
    plt.figure(figsize=(12, 12))
    predictions = model.predict(test_X[:25])
    for i in range(25):
        plt.subplot(5, 5, i + 1)
        plt.imshow(test_X[i])
        plt.title(f"True: {test_Y[i]}, Pred: {predictions[i].argmax()}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()


# ---------------- Prediction Condition-wise ----------------
def prediction_condition_wise(model, test_X, test_Y):
    predictions = model.predict(test_X)
    even_indices = [i for i in range(len(test_Y)) if test_Y[i] % 2 == 0]
    plt.figure(figsize=(12, 12))
    total_print = 25
    count = 0
    for i in even_indices:
        if count >= total_print:
            break
        plt.subplot(5, 5, count + 1)
        plt.imshow(test_X[i])
        plt.title(f"True: {test_Y[i]}, Pred: {predictions[i].argmax()}")
        plt.axis('off')
        count += 1
    plt.tight_layout()
    plt.show()


# ---------------- Main ----------------
if __name__ == '__main__':
    main()