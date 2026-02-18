import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LeakyReLU, BatchNormalization, Flatten, Reshape, Conv1D, MaxPooling1D, Dropout
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import tkinter as tk
from tkinter import messagebox
import warnings
warnings.filterwarnings("ignore")

# Load full dataset (not just 20 rows)
data_path = "/Users/sirihasini/Desktop/Epileptic_Seizures_Project/Epileptic_Seizure_Recognition.csv"
df = pd.read_csv(data_path)

# Preprocess
X = df.iloc[:, 1:-1].values
y = df.iloc[:, -1].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Use stratified split to maintain class balance
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_idx, test_idx in split.split(X_scaled, y):
    X_train = X_scaled[train_idx]
    X_test = X_scaled[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

# Tkinter GUI
root = tk.Tk()
root.title("Seizure Prediction System")
root.geometry("600x400")
status_label = tk.Label(root, text="Step 1: Dataset loaded successfully!", font=("Arial", 14))
status_label.pack(pady=20)

# Step 2: EEG Graph
def show_eeg_graph():
    status_label.config(text="Step 2: EEG Signal Visualization")
    plt.figure(figsize=(10, 5))
    sns.histplot(X_train[:, 0], kde=True, color="blue", label="Interictal")
    sns.histplot(X_train[y_train == 1][:, 0], kde=True, color="red", label="Preictal")
    plt.title("EEG Signal Distribution")
    plt.legend()
    plt.show()
    status_label.config(text="Step 2 Complete! Click 'Train GAN'.")

# Step 3: Train GAN
latent_dim = 100
generator = Sequential([
    Dense(128, input_dim=latent_dim),
    LeakyReLU(0.2),
    BatchNormalization(),
    Dense(256),
    LeakyReLU(0.2),
    BatchNormalization(),
    Dense(X_train.shape[1], activation='tanh')
])

discriminator = Sequential([
    Dense(256, input_dim=X_train.shape[1]),
    LeakyReLU(0.2),
    Dense(128),
    LeakyReLU(0.2),
    Dense(1, activation='sigmoid')
])

gan = Sequential([generator, discriminator])
generator.compile(loss='binary_crossentropy', optimizer='adam')
discriminator.compile(loss='binary_crossentropy', optimizer='adam')

def train_gan():
    status_label.config(text="Step 3: Training GAN...")
    for epoch in range(100):
        noise = np.random.normal(0, 1, (16, latent_dim))
        gen_data = generator.predict(noise)
        real_data = X_train[np.random.randint(0, X_train.shape[0], 16)]
        X_combined = np.vstack((real_data, gen_data))
        y_combined = np.hstack((np.ones(16), np.zeros(16)))
        discriminator.train_on_batch(X_combined, y_combined)
        noise = np.random.normal(0, 1, (16, latent_dim))
        gan.train_on_batch(noise, np.ones(16))
    status_label.config(text="GAN Training Complete! Click 'Show GAN Graph'.")

# Step 4: Show GAN Graph
def show_gan_graph():
    status_label.config(text="Step 4: Showing GAN EEG Graph")
    noise = np.random.normal(0, 1, (10, latent_dim))
    synthetic_data = generator.predict(noise)
    plt.figure(figsize=(10, 5))
    sns.kdeplot(X_train[:, 0], label="Real EEG", color="blue")
    sns.kdeplot(synthetic_data[:, 0], label="Synthetic EEG (GAN)", color="green")
    plt.title("Real vs. GAN-Generated EEG Signal")
    plt.legend()
    plt.show()
    status_label.config(text="Step 4 Complete! Click 'Train Model'.")

# Step 5: Train CNN + SVM
def train_model():
    status_label.config(text="Step 5: Training CNN + SVM")
    X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    cnn = Sequential([
        Conv1D(64, 3, activation='relu', input_shape=(X_train.shape[1], 1)),
        MaxPooling1D(2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    cnn.fit(X_train_cnn, y_train, epochs=5, batch_size=16, validation_data=(X_test_cnn, y_test))

    X_train_feat = cnn.predict(X_train_cnn)
    X_test_feat = cnn.predict(X_test_cnn)

    global accuracy
    svm = SVC(kernel="rbf", probability=True)
    svm.fit(X_train_feat, y_train)
    accuracy = svm.score(X_test_feat, y_test) * 100
    status_label.config(text="Step 5 Complete! Click 'Show Accuracy'.")

# Final Result
def show_accuracy():
    result = tk.Toplevel(root)
    result.title("Final Accuracy")
    tk.Label(result, text=f"Seizure Prediction Accuracy: {accuracy:.2f}%", font=("Arial", 14)).pack(pady=20)
    tk.Button(result, text="Exit", command=root.destroy).pack(pady=10)

# GUI Buttons
tk.Button(root, text="Show EEG Graph", command=show_eeg_graph).pack(pady=5)
tk.Button(root, text="Train GAN", command=train_gan).pack(pady=5)
tk.Button(root, text="Show GAN EEG Graph", command=show_gan_graph).pack(pady=5)
tk.Button(root, text="Train Model", command=train_model).pack(pady=5)
tk.Button(root, text="Show Accuracy", command=show_accuracy).pack(pady=5)

root.mainloop()
