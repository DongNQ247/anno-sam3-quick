import json
from types import SimpleNamespace

import httpx2
import pytest
from typesafe_sdk import RetryPolicy, TypeSafeClient, TypeSafeError

from anno_sam3.config import ClassPrompt, Prompts
from anno_sam3.jev import Jev, JevError
from anno_sam3.judge import JudgeFatal

CFG = {"model": "jev-1.14.0", "key_env": "TYPESAFE_API_KEY", "timeout": 5, "retries": 2}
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


def server(*responses, sent):
    """The real SDK over a fake transport; the last response repeats."""
    def handle(request):
        sent.append(request)
        status, headers = responses[min(len(sent), len(responses)) - 1]
        return httpx2.Response(status, headers=headers, content="{}")

    return TypeSafeClient(
        api_key="test", model="jev-1.14.0", retry=RetryPolicy(max_retries=0), transport=httpx2.MockTransport(handle)
    )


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
    client, waits = FailingJevClient(), []
    with pytest.raises(JevError):
        Jev(CFG, PROMPTS, client, waits.append).ask(project, image_file, boxes(1))
    assert client.calls == 3 and waits == [30, 60]


def test_finished_batches_survive_a_failure(project, image_file):
    class SecondFails(FakeJevClient):
        def system_one(self, state, questions):
            if self.batches:
                raise TypeSafeError("boom")
            return super().system_one(state, questions)

    with pytest.raises(JevError):
        Jev(CFG, PROMPTS, SecondFails(), [].append).ask(project, image_file, boxes(11))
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


@pytest.mark.parametrize(
    "status,attempts", [(400, 1), (401, 1), (403, 1), (404, 1), (413, 1), (422, 1), (500, 3)]
)
def test_errors_that_cannot_succeed_are_not_retried(project, image_file, status, attempts):
    sent, waits = [], []
    with pytest.raises(JevError) as error:
        Jev(CFG, PROMPTS, server((status, {}), sent=sent), waits.append).ask(project, image_file, boxes(1))
    assert len(sent) == attempts and len(waits) == attempts - 1
    assert isinstance(error.value, JudgeFatal) == (status in (401, 403))


@pytest.mark.parametrize(
    "status, headers, slept",
    [
        (429, {}, [30, 60]),
        (429, {"retry-after": "7"}, [7, 7]),
        (429, {"retry-after": "0"}, [0, 0]),
        (429, {"retry-after": "300"}, [300, 300]),
        (408, {}, [30, 60]),
        (500, {}, [30, 60]),
        (502, {}, [30, 60]),
        (503, {}, [30, 60]),
        (503, {"retry-after": "7"}, [7, 7]),
        (408, {"retry-after-ms": "1500"}, [1.5, 1.5]),
    ],
)
def test_waits_before_each_retry(project, image_file, status, headers, slept):
    sent, waits = [], []
    with pytest.raises(JevError):
        Jev(CFG, PROMPTS, server((status, headers), sent=sent), waits.append).ask(project, image_file, boxes(1))
    assert waits == slept and len(sent) == 3


@pytest.mark.parametrize("status", [429, 503])
def test_a_wait_over_five_minutes_fails_at_once(project, image_file, status):
    sent, waits = [], []
    client = server((status, {"retry-after": "301"}), sent=sent)
    with pytest.raises(JevError, match="301 s") as error:
        Jev(CFG, PROMPTS, client, waits.append).ask(project, image_file, boxes(1))
    assert waits == [] and len(sent) == 1 and not isinstance(error.value, JudgeFatal)


def test_no_retries_configured_means_no_wait(project, image_file):
    sent, waits = [], []
    with pytest.raises(JevError):
        Jev({**CFG, "retries": 0}, PROMPTS, server((429, {}), sent=sent), waits.append).ask(
            project, image_file, boxes(1)
        )
    assert waits == [] and len(sent) == 1


def test_connection_failure_waits_then_succeeds(project, image_file):
    class DropsOnce(FakeJevClient):
        dropped = False

        def system_one(self, state, questions):
            if not self.dropped:
                self.dropped = True
                raise TypeSafeError("connection lost")
            return super().system_one(state, questions)

    waits = []
    assert len(Jev(CFG, PROMPTS, DropsOnce(), waits.append).ask(project, image_file, boxes(2))) == 2
    assert waits == [30]


def test_each_wait_is_announced(project, image_file, capsys):
    client = server((503, {}), (429, {"retry-after": "7"}), (500, {}), sent=[])
    with pytest.raises(JevError):
        Jev(CFG, PROMPTS, client, [].append).ask(project, image_file, boxes(1))
    assert capsys.readouterr().out == "Jev: HTTP 503, retrying in 30 s\nJev: HTTP 429, retrying in 7 s\n"


def test_a_wait_after_a_lost_connection_is_announced(project, image_file, capsys):
    with pytest.raises(JevError):
        Jev({**CFG, "retries": 1}, PROMPTS, FailingJevClient(), [].append).ask(project, image_file, boxes(1))
    assert capsys.readouterr().out == "Jev: no answer, retrying in 30 s\n"


@pytest.mark.parametrize(
    "bad_probs",
    [
        {"pothole": float("nan"), "unsure": 0.0, "other": 0.0},
        {"Pothole": 1.0},
        {"wrong": 1},
    ],
)
def test_bad_probability_is_not_cached(project, image_file, bad_probs):
    class BadOnce(FakeJevClient):
        def system_one(self, state, questions):
            if not self.batches:
                self.batches.append(list(questions))
                data = {"answers": {"c0": {"probabilities": bad_probs}}}
                return SimpleNamespace(model_dump=lambda mode: data)
            return super().system_one(state, questions)

    client = BadOnce()
    with pytest.raises(JevError):
        Jev(CFG, PROMPTS, client).ask(project, image_file, boxes(1))
    out = Jev(CFG, PROMPTS, client).ask(project, image_file, boxes(1))
    assert len(client.batches) == 2 and out[0]["pothole"] == 0.08


def test_jev_counts_answered_batches(project, image_file):
    j = Jev(CFG, PROMPTS, FakeJevClient())
    assert j.answered == 0
    j.ask(project, image_file, boxes(11))
    assert j.answered == 2
