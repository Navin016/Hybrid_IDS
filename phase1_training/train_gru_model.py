import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Input
import seaborn as sns
import matplotlib.pyplot as plt


def train_gru(X, y, save_path):

    print("\n==============================")
    print("GRU MODEL TRAINING STARTED")
    print("==============================\n")

    # split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # reshape for GRU
    X_train = np.array(X_train).reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = np.array(X_test).reshape(X_test.shape[0], X_test.shape[1], 1)

    # build model
    model = Sequential()

    model.add(Input(shape=(X_train.shape[1], 1)))

    # 🔥 Stacked GRU (fixed)
    model.add(GRU(64, return_sequences=True))
    model.add(Dropout(0.3))

    model.add(GRU(32))
    model.add(Dropout(0.3))

    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # model summary (important)
    print("\nModel Summary:")
    model.summary()

    # training
    history = model.fit(
        X_train,
        y_train,
        epochs=15,
        batch_size=32,
        class_weight={0:1.5, 1:1},
        verbose=1
    )

    # evaluation
    loss, accuracy = model.evaluate(X_test, y_test)

    print("\nGRU Model Accuracy:", accuracy)

    # predictions
    y_pred = model.predict(X_test)
    y_pred = (y_pred > 0.5).astype(int).flatten()

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

    plt.title("GRU Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig(save_path + "/gru_confusion_matrix.png")
    plt.close()

    # save model
    model.save(save_path + "/gru_model.keras")

    print("\nGRU training completed successfully.\n")