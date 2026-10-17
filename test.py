import numpy as np
from keras.utils import to_categorical

labels = [1, 2, 3, 4, 5, 6, 7]

x = to_categorical(labels).astype(int)

print(x)