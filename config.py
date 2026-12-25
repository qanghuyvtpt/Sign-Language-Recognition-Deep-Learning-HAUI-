"""Project paths and hyperparameters."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
TRAIN_PATH = DATASET_DIR / "train"
VAL_PATH = DATASET_DIR / "val"
TEST_PATH = DATASET_DIR / "test"
MODEL_PATH = ROOT_DIR / "model_save"
LOG_DIR = ROOT_DIR / "runs" / "video_classification_experiment"

NUM_CLASSES = 20
NUM_FRAMES = 20
BATCH_SIZE = 4
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
HIDDEN_SIZE = 256
NUM_LAYERS = 2
DROPOUT = 0.3
