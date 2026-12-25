"""Evaluate a saved CNN-LSTM model and display classification metrics."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import (
    BATCH_SIZE, DROPOUT, HIDDEN_SIZE, MODEL_PATH, NUM_CLASSES, NUM_LAYERS,
    TEST_PATH,
)
from dataset import VideoDataset, create_df_from_path
from model import CNNLSTM


def evaluate_model(test_path=TEST_PATH, model_path=MODEL_PATH, classes=None,
                   device=None, show_plot=True):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = create_df_from_path(test_path)
    test_dataset = VideoDataset(test_df, classes=classes)
    loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = CNNLSTM(NUM_CLASSES, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, pretrained=False).to(device)
    checkpoint = model_path / "best.pth"
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    predictions, labels = [], []
    with torch.no_grad():
        for videos, batch_labels in tqdm(loader, desc="Testing"):
            outputs = model(videos.to(device))
            predictions.extend(outputs.argmax(1).cpu().numpy())
            labels.extend(batch_labels.numpy())
    predictions, labels = np.asarray(predictions), np.asarray(labels)

    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (weighted)")
    print(f"Recall:    {recall:.4f} (weighted)")
    print(f"F1-score:  {f1:.4f} (weighted)")
    print("\nClassification report:\n")
    print(classification_report(
        labels, predictions, labels=list(range(len(test_dataset.classes))),
        target_names=test_dataset.classes, zero_division=0,
    ))

    matrix = confusion_matrix(labels, predictions, labels=list(range(len(test_dataset.classes))))
    if show_plot:
        plt.figure(figsize=(15, 12))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                    xticklabels=test_dataset.classes, yticklabels=test_dataset.classes)
        plt.title("Confusion Matrix - Test Set")
        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()
    return {"accuracy": accuracy, "precision_weighted": precision,
            "recall_weighted": recall, "f1_weighted": f1, "confusion_matrix": matrix}


if __name__ == "__main__":
    evaluate_model()
