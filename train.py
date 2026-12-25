"""Train the CNN-LSTM sign-language classifier."""

import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from config import (
    BATCH_SIZE, DROPOUT, HIDDEN_SIZE, LEARNING_RATE, LOG_DIR, MODEL_PATH,
    NUM_CLASSES, NUM_EPOCHS, NUM_LAYERS, TRAIN_PATH, VAL_PATH, WEIGHT_DECAY,
)
from dataset import VideoDataset, create_df_from_path
from model import CNNLSTM


def train_model(model, train_loader, val_loader, criterion, optimizer, device,
                num_epochs=NUM_EPOCHS, model_path=MODEL_PATH, log_dir=LOG_DIR):
    model_path.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    best_val_loss = float("inf")
    try:
        for epoch in range(num_epochs):
            start_time = time.time()
            model.train()
            train_loss = train_correct = train_total = 0
            train_bar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}] Training")
            for videos, labels in train_bar:
                videos, labels = videos.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(videos)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * videos.size(0)
                train_correct += (outputs.argmax(1) == labels).sum().item()
                train_total += videos.size(0)
                train_bar.set_postfix(loss=f"{train_loss / train_total:.4f}",
                                      acc=f"{train_correct / train_total:.4f}")

            model.eval()
            val_loss = val_correct = val_total = 0
            with torch.no_grad():
                for videos, labels in tqdm(val_loader, desc="Validation"):
                    videos, labels = videos.to(device), labels.to(device)
                    outputs = model(videos)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * videos.size(0)
                    val_correct += (outputs.argmax(1) == labels).sum().item()
                    val_total += videos.size(0)

            train_loss /= train_total
            train_acc = train_correct / train_total
            val_loss /= val_total
            val_acc = val_correct / val_total
            print(
                f"Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {train_loss:.4f} "
                f"- Train Acc: {train_acc:.4f} - Val Loss: {val_loss:.4f} "
                f"- Val Acc: {val_acc:.4f} - Time: {time.time() - start_time:.2f}s"
            )
            for name, value in (("Loss/Train", train_loss), ("Accuracy/Train", train_acc),
                                ("Loss/Val", val_loss), ("Accuracy/Val", val_acc)):
                writer.add_scalar(name, value, epoch)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), model_path / "best.pth")
                print(f"Saved best model: {model_path / 'best.pth'}")

        torch.save(model.state_dict(), model_path / "final.pth")
        print(f"Saved final model: {model_path / 'final.pth'}")
    finally:
        writer.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    train_dataset = VideoDataset(create_df_from_path(TRAIN_PATH))
    val_dataset = VideoDataset(create_df_from_path(VAL_PATH), classes=train_dataset.classes)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = CNNLSTM(NUM_CLASSES, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, pretrained=True).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    train_model(model, train_loader, val_loader, criterion, optimizer, device)


if __name__ == "__main__":
    main()

