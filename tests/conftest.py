from types import SimpleNamespace

import pytest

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
