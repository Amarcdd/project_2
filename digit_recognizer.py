"""
Handwritten Digit Recognizer
Trains a classifier (MLP - a simple neural network) on the classic
scikit-learn "digits" dataset (8x8 grayscale images of digits 0-9).
No external downloads needed - runs in seconds.
"""

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

def main():
    # 1. Load data
    digits = load_digits()
    X, y = digits.data, digits.target
    print(f"Dataset shape: {X.shape} (samples x pixel-features)")
    print(f"Classes: {np.unique(y)}")

    # 2. Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Train a small neural network (MLP acts like a simple CNN substitute here)
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=300,
        random_state=42
    )
    clf.fit(X_train, y_train)

    # 4. Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # 5. Show a few predictions
    print("\nSample predictions (true -> predicted):")
    for i in range(10):
        print(f"  {y_test[i]} -> {y_pred[i]}")

if __name__ == "__main__":
    main()
