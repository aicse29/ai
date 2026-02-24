import tensorflow as tf 
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model

def build_model():
    inputs = Input((8,))
    h1 = Dense(4, activation="ReLU", name="h1_layer")(inputs)
    h2 = Dense(8, activation= "ReLU", name="h2_layer")(h1)
    h3 = Dense(4, activation="ReLU", name="h2_layer")(h2)
    outputs = Dense(10, activation = "softmax")(h3)
    model = Model(inputs, outputs)
    model.summary(show_trainable=True)
    return model

def main():
    model = build_model()
    model.compile(optimizer="adam", loss="categorical_crossentropy",metrics=["accuracy"])

if __name__ == "__main__":
    main()
