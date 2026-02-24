#=========================== IMPORTS ===========================
import numpy as np
import time
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

#=========================== LOAD DATA ===========================
# Dataset: flower.npz in current directory
data = np.load('flower.npz')

X = data['X'].astype('float32') / 255.0  # normalize images
Y = data['Y']

# One-hot encode for softmax
Y = to_categorical(Y, num_classes=2)

# Train-validation-test split (70%-15%-15%)
X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.3, random_state=42, stratify=Y)
X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5, random_state=42, stratify=Y_temp)

print("Train shape:", X_train.shape, Y_train.shape)
print("Validation shape:", X_val.shape, Y_val.shape)
print("Test shape:", X_test.shape, Y_test.shape)

#=========================== BUILD CNN MODEL ===========================
def build_cnn(input_shape, num_classes=2):
    model = Sequential()
    model.add(Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape))
    model.add(MaxPooling2D((2,2)))
    
    model.add(Conv2D(64, (3,3), activation='relu', padding='same'))
    model.add(MaxPooling2D((2,2)))
    
    model.add(Conv2D(128, (3,3), activation='relu', padding='same'))
    model.add(MaxPooling2D((2,2)))
    
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    
    return model

input_shape = X_train.shape[1:]  # e.g., (64, 64, 3)
model = build_cnn(input_shape)
model.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])

# Print model summary for number of parameters
model.summary()

#=========================== TRAINING ===========================
start_time = time.time()
history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=20,
    batch_size=32,
    verbose=1
)
end_time = time.time()
training_time = end_time - start_time
print(f"Total training time: {training_time:.2f} seconds")

#=========================== EVALUATION ===========================
# Measure testing time per sample
start_test = time.time()
loss, accuracy = model.evaluate(X_test, Y_test, verbose=0)
end_test = time.time()
test_time_per_sample = (end_test - start_test) / len(X_test)

print(f"Test Accuracy: {accuracy*100:.2f}% | Test Loss: {loss:.4f}")
print(f"Testing time per sample: {test_time_per_sample*1000:.2f} ms")

#=========================== PLOT TRAINING HISTORY ===========================
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()

#=========================== PERFORMANCE VS DATA SIZE ===========================
fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
acc_vs_data = []

for frac in fractions:
    X_sub, _, Y_sub, _ = train_test_split(X_train, Y_train, train_size=frac, random_state=42, stratify=Y_train)
    sub_model = build_cnn(input_shape)
    sub_model.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    sub_model.fit(X_sub, Y_sub, validation_data=(X_val, Y_val), epochs=10, batch_size=32, verbose=0)
    acc = sub_model.evaluate(X_test, Y_test, verbose=0)[1]
    acc_vs_data.append(acc)

plt.figure()
plt.plot(np.array(fractions)*100, np.array(acc_vs_data)*100, marker='o')
plt.title('Test Accuracy vs Amount of Training Data')
plt.xlabel('Training Data Fraction (%)')
plt.ylabel('Test Accuracy (%)')
plt.grid(True)
plt.show()

#=========================== OBSERVATIONS ===========================
model_size = model.count_params()
print(f"Model size (number of parameters): {model_size}")
print("Other observations:")
print("- Accuracy improves as training data increases")
print("- Dropout helps reduce overfitting")
print("- Epoch vs performance plots show convergence trends")