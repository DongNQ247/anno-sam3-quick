import json
from types import SimpleNamespace

import httpx2
import pytest
from PIL import Image
from typesafe_sdk import RetryPolicy, TypeSafeClient, TypeSafeError

from anno_sam3.config import ClassPrompt, Prompts
from anno_sam3.jev import Jev, JevError

CFG = {"enabled": True, "model": "jev-1.14.0", "key_env": "TYPESAFE_API_KEY", "timeout": 5, "retries": 2}
PROMPTS = Prompts(
    {0: ClassPrompt("pothole", ["pothole"], "Material is lost."), 3: ClassPrompt("unsure", [], "")}, [3], "Cracks."
)
CHANGED = Prompts({0: ClassPrompt("pothole", ["pothole"], "A hole."), 3: PROMPTS.classes[3]}, [3], "Cracks.")


class FakeJevClient:
    def __init__(self):
        self.batches = []

    def system_one(self, state, questions):
        self.batches.append(list(questions))
        answers = {}
        for key, question in questions.items():
            assert key in state
            # probability of the first label encodes the position, to check ordering
            labels = list(question.criteria)
            first = (len(self.batches) - 1) * 8 + int(key[1:])
            answers[key] = {"probabilities": {n: (first / 100 if n == labels[0] else 0.0) for n in labels}}
        data = {"answers": answers, "usage": {"input_tokens": 100, "output_tokens": 10}}
        return SimpleNamespace(model_dump=lambda mode: data)


class FailingJevClient:
    calls = 0

    def system_one(self, state, questions):
        self.calls += 1
        raise TypeSafeError("boom")


def boxes(n):
    return [(10.0 * i, 10.0, 10.0 * i + 30, 40.0) for i in range(n)]


def test_batches_of_8_in_order(project, image_file):
    client = FakeJevClient()
    j = Jev(CFG, PROMPTS, client)
    out = j.ask(project, image_file, boxes(11))
    assert len(out) == 11 and [len(r) for r in client.batches] == [8, 3]
    assert set(out[0]) == {"pothole", "unsure", "other"} and j.tokens == 220
    assert [round(a["pothole"] * 100) for a in out] == list(range(11))


def test_cached_until_description_changes(project, image_file):
    client = FakeJevClient()
    first = Jev(CFG, PROMPTS, client).ask(project, image_file, boxes(3))
    assert Jev(CFG, PROMPTS, client).ask(project, image_file, boxes(3)) == first
    assert len(client.batches) == 1
    Jev(CFG, CHANGED, client).ask(project, image_file, boxes(3))
    assert len(client.batches) == 2


def test_failure_raises_after_retries(project, image_file):
    client = FailingJevClient()
    with pytest.raises(JevError):
        Jev(CFG, PROMPTS, client).ask(project, image_file, boxes(1))
    assert client.calls == 3


def test_finished_batches_survive_a_failure(project, image_file):
    class SecondFails(FakeJevClient):
        def system_one(self, state, questions):
            if self.batches:
                raise TypeSafeError("boom")
            return super().system_one(state, questions)

    with pytest.raises(JevError):
        Jev(CFG, PROMPTS, SecondFails()).ask(project, image_file, boxes(11))
    retry = FakeJevClient()
    Jev(CFG, PROMPTS, retry).ask(project, image_file, boxes(11))
    assert [len(r) for r in retry.batches] == [3]


def test_request_through_real_sdk_without_network(project, image_file):
    """The installed SDK accepts our state and questions; only the server side is faked."""
    sent = []

    def handle(request):
        sent.append(request)
        probabilities = {"pothole": 0.7, "unsure": 0.1, "other": 0.2}
        answer = {"type": "choice", "choice": "pothole", "probabilities": probabilities, "confidence": 0.7}
        body = {"model": "jev-1.14.0", "answers": {"c0": answer}, "usage": {"input_tokens": 7, "output_tokens": 3}}
        return httpx2.Response(200, content=json.dumps(body))

    client = TypeSafeClient(
        api_key="test", model="jev-1.14.0", retry=RetryPolicy(max_retries=0), transport=httpx2.MockTransport(handle)
    )
    j = Jev(CFG, PROMPTS, client)
    assert j.ask(project, image_file, boxes(1))[0]["pothole"] == 0.7
    assert j.tokens == 10 and len(sent) == 1


def test_samples_and_dataset_images_of_one_name_keep_separate_caches(project):
    paths = [project.samples_images / "x.png", project.images / "x.png"]
    for size, path in zip((100, 200), paths, strict=True):
        Image.new("RGB", (size, size)).save(path)
    client = FakeJevClient()
    for path in paths * 2:
        Jev(CFG, PROMPTS, client).ask(project, path, boxes(1))
    assert len(client.batches) == 2


@pytest.mark.parametrize("status,attempts", [(401, 1), (403, 1), (413, 1), (500, 3)])
def test_errors_that_cannot_succeed_are_not_retried(project, image_file, status, attempts):
    sent = []

    def handle(request):
        sent.append(request)
        return httpx2.Response(status, content="{}")

    client = TypeSafeClient(
        api_key="test", model="jev-1.14.0", retry=RetryPolicy(max_retries=0), transport=httpx2.MockTransport(handle)
    )
    with pytest.raises(JevError):
        Jev(CFG, PROMPTS, client).ask(project, image_file, boxes(1))
    assert len(sent) == attempts
