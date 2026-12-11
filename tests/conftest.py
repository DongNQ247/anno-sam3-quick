
import json

import pytest
import yaml
from PIL import Image, ImageDraw

from anno_sam3 import config


@pytest.fixture
def project(tmp_path):
    config.init(tmp_path)
    (tmp_path / "datasets/data.yaml").write_text("names: {0: pothole, 3: unsure}\n")
    (tmp_path / "label.md").write_text("Label potholes.\n")
    return config.Project(tmp_path)


class FakeSam:
    """Detections by (phrase, tile size); `encodes` and `finds` count model calls."""

    signature = "fake"

    def __init__(self, answer=lambda image, phrase: []):
        self.answer = answer
        self.encodes = self.finds = self.loads = 0

    def load(self):
        self.loads += 1

    def encode(self, image):
        self.encodes += 1
        return image

    def find(self, state, phrase):
        self.finds += 1
        return self.answer(state, phrase)


@pytest.fixture
def fake_sam():
    return FakeSam()


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "img.jpg"
    Image.new("RGB", (1000, 500)).save(path)
    return path

PROMPTS_YAML = """
classes:
  0: {name: pothole, sam3: [good, bad], describe: "Material is lost."}
  3: {name: unsure, sam3: [], describe: "Cannot be judged."}
ignore_classes: [3]
other: "Cracks."
"""
OBJECT = (100, 100, 150, 150)  # the white square the fake detector "sees"
WRONG = (600.0, 300.0, 660.0, 360.0)


def square_image(path, square=True):
    img = Image.new("RGB", (1000, 500))
    if square:
        ImageDraw.Draw(img).rectangle([100, 100, 149, 149], fill="white")
    img.save(path, "PNG")


def seeing(image, phrase):
    """"good" finds the square, but only in tiles; "bad" reports a box that holds nothing."""
    if phrase == "bad":
        return [(0.9, (200.0, 20.0, 240.0, 60.0))] if image.size == (1000, 500) else []
    box = image.getbbox()
    return [(0.9, box)] if box and image.size != (1000, 500) else []


def noisy(image, phrase):
    """In the whole image: the square, and a stronger false box."""
    if phrase != "good" or image.size != (1000, 500) or not image.getbbox():
        return []
    return [(0.6, image.getbbox()), (0.7, WRONG)]


class FakeJev:
    def __init__(self, probability=lambda box: 1.0 if box[0] < 500 else 0.0):
        self.probability = probability
        self.tokens = 0
        self.asked = []

    def ask(self, p, path, boxes):
        self.asked.extend(boxes)
        self.tokens += len(boxes)
        return [{"pothole": self.probability(b), "unsure": 0.0, "other": 0.0} for b in boxes]


@pytest.fixture
def sample_project(project):
    project.prompts_yaml.write_text(PROMPTS_YAML)
    for name in ("s1", "s2"):
        square_image(project.samples_images / f"{name}.png")
        (project.samples_labels / f"{name}.txt").write_text("0 0.125 0.25 0.05 0.1\n")
    return project


@pytest.fixture
def prompts():
    return config.parse_prompts(yaml.safe_load(PROMPTS_YAML), {0: "pothole", 3: "unsure"})


@pytest.fixture
def changed_prompts():
    return config.parse_prompts(
        yaml.safe_load(PROMPTS_YAML.replace("Material is lost.", "A hole.")), {0: "pothole", 3: "unsure"}
    )


def set_engine(p, engine, section="judge", **extra):
    """Choose `judge.engine` (or `compile.engine` with section="compile") in the project's config.json."""
    data = json.loads(p.config_path.read_text())
    data[section]["engine"] = engine
    for key, value in extra.items():
        data[section][key] = value
    p.config_path.write_text(json.dumps(data))
    p.__dict__.pop("config", None)
