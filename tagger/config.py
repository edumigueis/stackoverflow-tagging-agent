"""Central place for paths and constants shared by training, API and app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# v1 data: the original dataset. v2 data: v1 + posts fetched from the StackOverflow API.
V1_DATA = DATA_DIR / "v1_stackoverflow_posts.csv"
EXTRA_DATA = DATA_DIR / "v2_extra_posts.csv"

# The 20 most frequent tags of the original dataset. Fixed so that every model
# version predicts exactly the same labels and results stay comparable.
TAGS = [
    "c#", "php", "java", "javascript", "iphone", "python", ".net", "asp.net",
    "jquery", "c++", "html", "mysql", "sql", "objective-c", "asp.net-mvc", "c",
    "ruby-on-rails", "css", "android", "sql-server",
]

SEED = 42
TEST_SIZE = 0.2
