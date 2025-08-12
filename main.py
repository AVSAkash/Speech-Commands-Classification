!pip install tensorflow tensorflow-datasets librosa

import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

ds = tfds.load("speech_commands", split="train", shuffle_files=True, as_supervised=False)
subset = ds.take(2000)

def preprocess(sample, sr=16000, max_len=44):
    audio = sample["audio"]
    label = sample["label"]
    y = audio.numpy().astype(np.float32)
    y = y / (np.max(np.abs(y)) + 1e-9)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc, label.numpy()

X, y = [], []
for sample in subset:
    feat, lbl = preprocess(sample)
    X.append(feat)
    y.append(lbl)

X = np.array(X)
y = np.array(y)
X = X[..., np.newaxis]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(40, 44, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(np.unique(y)), activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32
)

loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc:.4f}")
