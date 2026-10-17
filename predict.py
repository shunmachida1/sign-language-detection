import tensorflow.keras.models as tf
import numpy as np

actions = np.array(['hello', 'thanks', 'iloveyou'])

model = tf.load_model("models/action_model.keras")
model.load_weights

x_test = np.load("tests/x_test.npy")
y_test = np.load("tests/y_test.npy")

results = model.predict(x_test)


print(f"Prediction: {actions[np.argmax(results[2])]}")
print(f"Actual: {actions[np.argmax(y_test[2])]}")