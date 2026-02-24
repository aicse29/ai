# ===================== IMPORT LIBRARIES =====================
# tensorflow → neural network framework
# keras layers → building blocks of NN

import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model


# ===================== BUILD MODEL FUNCTION =====================
def build_fcf_nn():

    # Input layer with 8 neurons
    # shape=(8,) means each input sample has 8 features
    inputs = Input((8,))


    # -------- Hidden Layer 1 --------
    # 4 neurons with ReLU activation
    h1 = Dense(4, activation='relu', name='layer 1')(inputs)


    # -------- Hidden Layer 2 --------
    # 8 neurons
    h2 = Dense(8, activation='relu')(h1)


    # -------- Hidden Layer 3 --------
    # 4 neurons
    h3 = Dense(4, activation='relu')(h2)


    # -------- Output Layer --------
    # 10 neurons
    # softmax used for classification problems
    outputs = Dense(10, activation='softmax')(h3)


    # Create model object
    model = Model(inputs, outputs)


    # print architecture + parameters
    model.summary()

    return model



# ===================== MAIN FUNCTION =====================
def main():

    # build model
    model = build_fcf_nn()

    # compile model
    model.compile(
        optimizer='adam',              # optimization algorithm
        loss='categorical_crossentropy',  # classification loss
        metrics=['accuracy']
    )

    print("\nModel compiled successfully.")


# ===================== ENTRY POINT =====================
if __name__ == "__main__":
    main()