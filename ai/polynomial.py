# mohon


#======================= Necessary Imports =========================
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
import numpy as np
import matplotlib.pyplot as plt


#======================= Model Execution Flow =========================
def main():

  #--- Build model
  model = build_model()

  #--- Compile model
  model.compile(optimizer='adam', loss='mse', metrics=['mae'])


  #--- Prepare data
  (trainX, trainY), (valX, valY), (testX, testY) = prepare_train_val_test()


  #--- Train model
  history = model.fit(
      trainX, trainY,
      validation_data=(valX, valY),
      epochs=100
  )


  #--- Predict on test data
  y_pred = model.predict(testX)


  #--- Plot TRUE vs PREDICTED
  plt.figure()
  plt.scatter(testX, testY, label="True")
  plt.scatter(testX, y_pred, label="Predicted")
  plt.legend()
  plt.title("Prediction vs True Values")
  plt.show()


  #--- Plot LOSS curves
  plt.figure()
  plt.plot(history.history['loss'], label="Train Loss")
  plt.plot(history.history['val_loss'], label="Val Loss")
  plt.legend()
  plt.title("Training vs Validation Error")
  
  plt.xlabel("Epochs")
  plt.ylabel("MSE")
  
  
  plt.show()


  #--- Plot ACCURACY curves (MAE used as accuracy metric)
  plt.figure()
  plt.plot(history.history['mae'], label="Train Accuracy")
  plt.plot(history.history['val_mae'], label="Val Accuracy")
  plt.legend()
  plt.title("Training vs Validation Accuracy")
  plt.xlabel("Epochs")
  plt.ylabel("MAE")
  plt.show()

  #--- Show all plots in one figure using subplots
  # plt.figure(figsize=(15,5))

  # # 1️⃣ TRUE vs PREDICTED
  # plt.subplot(1, 3, 1)
  # plt.scatter(testX, testY, label="True")
  # plt.scatter(testX, y_pred, label="Predicted")
  # plt.title("Prediction vs True")
  # plt.legend()

  # # 2️⃣ LOSS CURVE
  # plt.subplot(1, 3, 2)
  # plt.plot(history.history['loss'], label="Train Loss")
  # plt.plot(history.history['val_loss'], label="Val Loss")
  # plt.title("Loss Curve")
  # plt.legend()

  # # 3️⃣ ACCURACY (MAE)
  # plt.subplot(1, 3, 3)
  # plt.plot(history.history['mae'], label="Train MAE")
  # plt.plot(history.history['val_mae'], label="Val MAE")
  # plt.title("MAE Curve")
  # plt.legend()

  # plt.tight_layout()
  # plt.show()
  #--- Evaluate model performance
  mse, mae = model.evaluate(testX, testY)
  print("Test MSE:", mse)
  print("Test MAE:", mae)



#======================= Model Construction =========================
def build_model():

  inputs = Input((1,))

  # Required hidden layers
  h0 = Dense(32, activation='relu')(inputs)
  h1 = Dense(64, activation='relu')(h0)
  h2 = Dense(128, activation='relu')(h1)

  outputs = Dense(1)(h2)

  model = Model(inputs, outputs)

  # show architecture + parameter count
  model.summary(show_trainable=True)

  return model



#======================= Polynomial Function =========================
def my_polynomial(x):

  # Required equation
  # y = 5x^3 − 10x^2 − 20x + 10
  y = 5*x**3 - 10*x**2 - 20*x + 10

  return y



#======================= Normalization Function =========================
def normalize(data):

  min_val = np.min(data)
  max_val = np.max(data)

  # scale to [-1,1]
  norm = 2*(data - min_val)/(max_val - min_val) - 1

  return norm



#======================= Data Processing =========================
def data_process(n=10000):

  # generate x in range [-20,20]
  x = np.random.uniform(low=-20, high=20, size=n)

  # compute polynomial y
  y = my_polynomial(x)

  # normalize both
  x = normalize(x)
  y = normalize(y)

  return x, y



#======================= Data Splitting =========================
def prepare_train_val_test():

  x, y = data_process()
  total_n = len(x)

  # shuffle dataset
  indices = np.random.permutation(total_n)
  x, y = x[indices], y[indices]


  # required split
  train_n = int(total_n * 0.90)
  val_n   = int(total_n * 0.05)
  test_n  = int(total_n * 0.05)


  trainX = x[:train_n]
  trainY = y[:train_n]

  valX = x[train_n:train_n+val_n]
  valY = y[train_n:train_n+val_n]

  testX = x[train_n+val_n:]
  testY = y[train_n+val_n:]


  print('total:', total_n,
        'train:', len(trainX),
        'val:', len(valX),
        'test:', len(testX))

  return (trainX, trainY), (valX, valY), (testX, testY)



#======================= Entry Point =========================
if __name__ == '__main__':
  main()