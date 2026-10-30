import os
import numpy as np

import tensorflow as tf

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard, ModelCheckpoint, EarlyStopping
from keras.utils import to_categorical

input("Did you change the model number")

#CHANGE THIS VARIABLE TO CHANGE THE MODEL FILE
model_number = 10

#USE COMMAND TO RUN TENSORBOARD 
# python -m tensorboard.main --logdir=Logs

DATA_PATH = "MP_DATA"

actions = np.array(['hello', 'thanks', 'iloveyou'])

label_map = {label:num for num, label in enumerate(actions)}

#30 videos worth of data
num_sequences = 30

#Videos are going to be 30 frames in length
sequence_length = 30

sequences, labels = [], []

for action in actions: #Put together all the data
    for sequence in range(num_sequences):
        window = []

        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num))) #For each object in file put into window
            window.append(res)

        sequences.append(window)
        labels.append(label_map[action])

x = np.array(sequences)

y = to_categorical(labels).astype(int)

x_temp, x_test, y_temp, y_test = train_test_split(
    x, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=labels)

x_train, x_val, y_train, y_val = train_test_split(
    x_temp, y_temp,
    test_size=0.1765,
    random_state=42,
    stratify=np.argmax(y_temp, axis=1)
)

os.makedirs("datasets", exist_ok=True)

np.savez(
    f"datasets/action_model{model_number}_data.npz",
    x_train=x_train,
    y_train=y_train,
    x_val=x_val,
    y_val=y_val,
    x_test=x_test,
    y_test=y_test
)

print(f"Dataset split saved for model {model_number}")

log_dir = os.path.join('Logs', f'action_model{model_number}') #Webapp to monitor training
tb_callback = TensorBoard(log_dir=log_dir)

np.save("tests/x_test.npy", x_test)
np.save("tests/y_test.npy", y_test)

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1692)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), 
    loss='categorical_crossentropy', 
    metrics=['categorical_accuracy']
)

os.makedirs("models", exist_ok=True)

checkpoint = ModelCheckpoint( #Saves the Best Weights
    filepath=f"models/action_model{model_number}_best.keras",
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

early_stopping = EarlyStopping( #Stops once nothing improves for 20 Epochs
    monitor="val_loss",
    patience=35,
    restore_best_weights=True,
    mode="min",
    verbose=1
)

history = model.fit(
    x_train, 
    y_train, 
    epochs=200, 
    validation_data=(x_val, y_val), 
    callbacks=[
        tb_callback,
        checkpoint,
        early_stopping
    ]
)

#(x.shape) = (90, 30, 1692)

print(f"Model {model_number} Saved")

