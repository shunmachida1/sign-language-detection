import tensorflow as tf
from sklearn.metrics import multilabel_confusion_matrix, accuracy_score
import numpy as np

actions = np.array(['hello', 'thanks', 'iloveyou'])

model = tf.keras.models.load_model("models/action_model6.keras")

x_test = np.load("tests/x_test.npy")
y_test = np.load("tests/y_test.npy")

yhat = model.predict(x_test)

ytrue = np.argmax(y_test, axis=1).tolist()
yhat = np.argmax(yhat, axis=1).tolist()
print(yhat)
print(ytrue)
print(multilabel_confusion_matrix(ytrue, yhat))
print(accuracy_score(ytrue, yhat))

