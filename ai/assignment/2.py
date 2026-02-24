from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
import numpy as np

def main():
    inputs = Input((8,), name='input_layer')
    h1 = Dense(4, activation='relu', name='h1')(inputs)
    h2 = Dense(8, activation='relu', name='h2')(h1)
    h3 = Dense(4, activation='relu', name='h3')(h2)
    outputs = Dense(10, activation="softmax",name='output_layer')(h3)

    model = Model(inputs, outputs)
    model.summary(show_trainable=True)



if __name__ == '__main__':
    main()

