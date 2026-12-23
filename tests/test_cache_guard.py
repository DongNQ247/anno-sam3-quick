"""Pin the text and tiling that existing caches depend on.

If a test here fails, a change would silently disagree with files already in work/cache/.
"""

import hashlib
import json
from types import SimpleNamespace

import pytest

from anno_sam3 import detect, geometry, judge
from anno_sam3.gemini import Gemini
from anno_sam3.geometry import is_cut, tiles
from anno_sam3.jev import Jev, JevError

BOX = [(10.0, 10.0, 40.0, 40.0)]
GEMINI_CFG = {"model": "gemini-decision-1", "key_env": "GEMINI_API_KEY", "timeout": 5, "retries": 0}
JEV_CFG = {"model": "jev-1.14.0", "key_env": "TYPESAFE_API_KEY", "timeout": 5, "retries": 0}


def _sha(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def test_judge_question_is_unchanged(project, prompts, image_file):
    gemini_seen = []

    def post(body):
        gemini_seen.append(body)
        return {"answers": {"c0": {"probabilities": {"pothole": 0.5, "unsure": 0.0, "other": 0.5}}}}

    Gemini(GEMINI_CFG, prompts, post=post).ask(project, image_file, BOX)
    gemini_input = [{k: v for k, v in part.items() if k != "data"} for part in gemini_seen[0]["input"]]

    jev_seen = {}

    class CaptureClient:
        def system_one(self, state, questions):
            jev_seen["document"] = state["document"]
            jev_seen["questions"] = {
                k: {"instructions": q.instructions, "criteria": q.criteria} for k, q in questions.items()
            }
            data = {"answers": {"c0": {"probabilities": {"pothole": 0.5, "unsure": 0.0, "other": 0.5}}}}
            return SimpleNamespace(model_dump=lambda mode: data)

    Jev(JEV_CFG, prompts, CaptureClient()).ask(project, image_file, BOX)

    digest = _sha(
        {
            "intro": judge.INTRO,
            "gemini": {"input": gemini_input, "questions": gemini_seen[0]["questions"]},
            "jev": jev_seen,
        }
    )
    assert digest == "5fc1539ea11e2e1188ef52394ff31d14da35eb80fe4fa91a272454bdc782aa50", (
        "question text changed: bump judge.CROP_VERSION, then update this hash"
    )


def test_http_judge_signatures_are_unchanged(prompts):
    assert Jev(JEV_CFG, prompts).signature == "1d4ecb5b3fbb0c9011f53c97fd69e916d557dfc5cbe3905ce10312c65d45d632"
    assert Gemini(GEMINI_CFG, prompts).signature == "9ac9c084088de4d17f4d4c61c41d3c66e9be002977bceb0c59edc3ef86398ac7"


def test_sam3_tiling_is_unchanged():
    digest = _sha(
        {
            "overlap": geometry.OVERLAP,
            "floor": detect.FLOOR,
            "tiles": tiles(1000, 500, 2, 2),
            "cut": [
                is_cut((0, 10, 50, 50), (444, 0, 1000, 278), 1000, 500),
                is_cut((0, 0, 50, 50), (0, 0, 556, 278), 1000, 500),
                is_cut((10, 10, 555, 50), (0, 0, 556, 278), 1000, 500),
            ],
        }
    )
    assert digest == "13622c0e2deea132a09955fbe8fa156b0e06180aefc4dab8c0bb35f78aac8d03", (
        "SAM3 raw boxes would differ: add a version to the cache key in detect.py, then update this hash"
    )


def test_wrong_shaped_jev_reply_is_a_jev_error(project, prompts, image_file):
    class BadClient:
        def system_one(self, state, questions):
            data = {"answers": {"c0": {"probabilities": {"pothole": "high"}}}}
            return SimpleNamespace(model_dump=lambda mode: data)

    with pytest.raises(JevError):
        Jev(JEV_CFG, prompts, BadClient()).ask(project, image_file, BOX)
