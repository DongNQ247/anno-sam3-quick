import pytest

from anno_sam3.gemini import Gemini, GeminiError, GeminiHttpError
from anno_sam3.judge import JudgeFatal

CFG = {"model": "gemini-decision-1", "key_env": "GEMINI_API_KEY", "timeout": 5, "retries": 5}


def boxes(n):
    return [(10.0 * i, 10.0, 10.0 * i + 30, 40.0) for i in range(n)]


def ok(body):
    answers = {k: {"probabilities": {"pothole": 0.9, "unsure": 0.0, "other": 0.1}} for k in body["questions"]}
    return {"answers": answers, "usage": {"total_input_tokens": 100}}


def test_request_shape_and_probabilities(project, prompts, image_file):
    sent = []

    def post(body):
        sent.append(body)
        return ok(body)

    g = Gemini(CFG, prompts, post=post)
    out = g.ask(project, image_file, boxes(3))
    assert sent[0]["model"] == "gemini-decision-1" and set(sent[0]["questions"]) == {"c0", "c1", "c2"}
    assert [x["type"] for x in sent[0]["input"][:3]] == ["text", "image", "text"]
    assert sent[0]["input"][1]["mime_type"] == "image/png"
    criteria = sent[0]["questions"]["c0"]["criteria"]
    assert set(criteria) == {"pothole", "unsure", "other"} and "c0" in criteria["other"]
    assert out[0]["pothole"] == 0.9 and g.tokens == 100


def test_input_tokens_fallback_field(project, prompts, image_file):
    def post(body):
        return ok(body) | {"usage": {"input_tokens": 7}}

    g = Gemini(CFG, prompts, post=post)
    g.ask(project, image_file, boxes(1))
    assert g.tokens == 7


@pytest.mark.parametrize("status", [429, 500, 502, 503, None])
def test_retryable_failure_is_retried_then_succeeds(project, prompts, image_file, status):
    slept = []
    fails = [GeminiHttpError(status), GeminiHttpError(status)]

    def post(body):
        if fails:
            raise fails.pop()
        return ok(body)

    Gemini(CFG, prompts, post=post, sleep=slept.append).ask(project, image_file, boxes(1))
    assert slept == [30, 60]


def test_gives_up_after_configured_retries(project, prompts, image_file):
    calls = []

    def post(body):
        calls.append(1)
        raise GeminiHttpError(429)

    with pytest.raises(GeminiError, match="429"):
        Gemini({**CFG, "retries": 2}, prompts, post=post, sleep=lambda s: None).ask(project, image_file, boxes(1))
    assert len(calls) == 3


@pytest.mark.parametrize("status", [400, 401, 403])
def test_bad_request_or_key_is_not_retried(project, prompts, image_file, status):
    calls = []

    def post(body):
        calls.append(1)
        raise GeminiHttpError(status)

    with pytest.raises(GeminiError, match=str(status)) as error:
        Gemini(CFG, prompts, post=post, sleep=lambda s: None).ask(project, image_file, boxes(1))
    assert len(calls) == 1
    assert isinstance(error.value, JudgeFatal) == (status in (401, 403))


def test_failure_mid_image_keeps_finished_batches(project, prompts, image_file):
    n = [0]

    def post(body):
        n[0] += 1
        if n[0] == 2:
            raise GeminiHttpError(400)
        return ok(body)

    g = Gemini(CFG, prompts, post=post, sleep=lambda s: None)
    with pytest.raises(GeminiError):
        g.ask(project, image_file, boxes(11))
    again = []
    Gemini(CFG, prompts, post=lambda b: (again.append(1), ok(b))[1]).ask(project, image_file, boxes(11))
    assert len(again) == 1


def test_malformed_answer_is_an_error(project, prompts, image_file):
    with pytest.raises(GeminiError):
        Gemini(CFG, prompts, post=lambda b: {"answers": {}}).ask(project, image_file, boxes(1))


def test_key_never_in_error(project, prompts, image_file, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET123")
    with pytest.raises(GeminiError) as e:
        Gemini(CFG, prompts, post=lambda b: (_ for _ in ()).throw(GeminiHttpError(400))).ask(
            project, image_file, boxes(1)
        )
    assert "SECRET123" not in str(e.value) and "SECRET123" not in repr(e.value)


def test_real_post_maps_http_errors_without_the_key(prompts, monkeypatch):
    import io
    import urllib.error
    import urllib.request

    monkeypatch.setenv("GEMINI_API_KEY", "SECRET123")
    seen = {}

    def fake_urlopen(request, timeout):
        seen["key"] = request.get_header("X-goog-api-key")
        seen["url"] = request.full_url
        raise urllib.error.HTTPError(request.full_url, 403, "no", {}, io.BytesIO(b"SECRET123 echoed"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(GeminiError) as e:
        Gemini(CFG, prompts, sleep=lambda s: None)._call({"model": "m"})
    assert seen["key"] == "SECRET123" and seen["url"].endswith("/v1beta/decisions")
    assert "SECRET123" not in str(e.value) and "403" in str(e.value)


@pytest.mark.parametrize(
    "bad_probs",
    [
        {"pothole": float("nan"), "unsure": 0.0, "other": 0.0},
        {"Pothole": 1.0},
        {"wrong": 1},
    ],
)
def test_bad_probability_is_not_cached(project, prompts, image_file, bad_probs):
    calls = []

    def post(body):
        calls.append(1)
        if len(calls) == 1:
            return {"answers": {"c0": {"probabilities": bad_probs}}}
        return ok(body)

    g = Gemini(CFG, prompts, post=post)
    with pytest.raises(GeminiError):
        g.ask(project, image_file, boxes(1))
    out = g.ask(project, image_file, boxes(1))
    assert len(calls) == 2 and out[0]["pothole"] == 0.9


def test_truncated_reply_is_retried(prompts, monkeypatch):
    import http.client
    import io
    import json
    import urllib.request

    calls = []

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def flaky_urlopen(request, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"{")
        return FakeResp(json.dumps({"answers": {}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", flaky_urlopen)
    assert Gemini({**CFG, "retries": 2}, prompts, sleep=lambda s: None)._call({"model": "m"}) == {"answers": {}}
    assert len(calls) == 2

    calls.clear()

    def always_truncated(request, timeout):
        calls.append(1)
        raise http.client.IncompleteRead(b"{")

    monkeypatch.setattr(urllib.request, "urlopen", always_truncated)
    with pytest.raises(GeminiError):
        Gemini({**CFG, "retries": 2}, prompts, sleep=lambda s: None)._call({"model": "m"})
    assert len(calls) == 3


def test_gemini_counts_answered_batches(project, prompts, image_file):
    g = Gemini(CFG, prompts, post=ok)
    assert g.answered == 0
    g.ask(project, image_file, boxes(11))
    assert g.answered == 2
