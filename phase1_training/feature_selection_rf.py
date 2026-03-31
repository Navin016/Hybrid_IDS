#
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import json
import joblib
import seaborn as sns
import matplotlib.pyplot as plt


def select_features(X, y, save_path):

    # split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # train random forest
    rf = RandomForestClassifier(n_estimators=100)

    rf.fit(X_train, y_train)

    # predictions
    y_pred = rf.predict(X_test)

    # accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("\nRandom Forest Accuracy:", accuracy)

    # classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Random Forest Confusion Matrix")
    plt.savefig(save_path + "/rf_confusion_matrix.png")
    plt.close()

    # feature importance
    importances = rf.feature_importances_

    indices = np.argsort(importances)[::-1]

    # select top 20 features
    top_features = X.columns[indices[:20]]

    print("\nTop Selected Features:")
    print(top_features)

    X_selected = X[top_features]

    # save selected features
    with open(save_path + "/selected_features.json", "w") as f:
        json.dump(list(top_features), f)

    # save model
    joblib.dump(rf, save_path + "/rf_selector.pkl")

    return X_selected