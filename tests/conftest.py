from types import SimpleNamespace

import pytest
from PIL import Image

from anno_sam3 import config


@pytest.fixture
def project(tmp_path):
    config.init(tmp_path)
    (tmp_path / "datasets/data.yaml").write_text("names: {0: pothole, 3: unsure}\n")
    (tmp_path / "label.md").write_text("Gán ổ gà.\n")
    return config.Project(tmp_path)


class FakeClient:
    """OpenAI-shaped client answering from a queue."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        message = SimpleNamespace(content=self.replies.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def fake_client():
    return FakeClient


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
