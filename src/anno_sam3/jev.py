"""Jev scores each candidate box from a crop around it; answers are cached per image."""

import os
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image
from typesafe_sdk import Choice, RetryPolicy, TypeSafeAPIError, TypeSafeClient, TypeSafeError, TypeSafeRateLimitError
from typesafe_sdk import Image as JevImage

from anno_sam3.config import Project, Prompts
from anno_sam3.geometry import Box
from anno_sam3.judge import (
    JudgeError,
    JudgeFatal,
    ask_cached,
    criteria,
    crop,
    document,
    instruction,
    png,
    probabilities,
    signature,
)

WAIT = 30  # seconds, times the attempt number, when the server names no wait
MAX_WAIT = 300  # seconds; a longer wait asked by the server is an error instead


class JevError(JudgeError):
    """A Jev request failed after its configured retries."""


class JevAuthError(JevError, JudgeFatal):
    """Jev rejected the API key (HTTP 401/403)."""


def _retryable(error: TypeSafeError) -> bool:
    """Everything but a request the server refuses: 4xx other than timeout (408) and rate limit (429)."""
    status = getattr(error, "status", None)
    return status is None or status in (408, 429) or not 400 <= status < 500


def _wait(error: TypeSafeError, attempt: int) -> float:
    """Seconds to wait after failed attempt number `attempt` (from 1): what the server asks for, else a growing wait."""
    asked = None
    if isinstance(error, TypeSafeAPIError):  # the SDK reads Retry-After only for 429; a busy server (503) sends it too
        asked = TypeSafeRateLimitError(error.status, None, error.headers).retry_after_ms
    if asked is None:
        return WAIT * attempt
    if asked > MAX_WAIT * 1000:
        raise JevError(f"Jev failed: {error}; the server asks to wait {asked / 1000:.0f} s") from error
    return asked / 1000


class Jev:
    def __init__(self, cfg: dict, prompts: Prompts, client=None, sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg
        self.client = client
        self.tokens = 0
        self.answered = 0
        self.names = [c.name for c in prompts.classes.values()] + ["other"]
        self.document = document(prompts)
        self._sleep = sleep
        self.signature = signature("jev", cfg["model"], prompts)

    def ask(self, p: Project, path: Path, boxes: list[Box]) -> list[dict[str, float]]:
        """Probability per class name and `other`, one dict per box, in the order of `boxes`."""
        return ask_cached(p, path, boxes, ".jev.json", self.signature, self._send)

    def _client(self):
        if self.client is None:
            self.client = TypeSafeClient(
                api_key=os.environ[self.cfg["key_env"]],
                model=self.cfg["model"],
                timeout=self.cfg["timeout"],
                retry=RetryPolicy(max_retries=0),
                headers={"TypeSafe-Danger-Zone-Images": "true"},
            )
        return self.client

    def _send(self, image: Image.Image, boxes: list[Box]) -> list[dict[str, float]]:
        state: dict = {"document": self.document}
        questions = {}
        for j, box in enumerate(boxes):
            key = f"c{j}"
            state[key] = JevImage(png(crop(image, box)))
            questions[key] = Choice(instructions=instruction(key), criteria=criteria(key, self.names))
        try:
            client = self._client()
            for attempt in range(1 + self.cfg["retries"]):
                try:
                    data = client.system_one(state=state, questions=questions).model_dump(mode="json")
                    break
                except TypeSafeError as e:
                    if not _retryable(e) or attempt == self.cfg["retries"]:
                        raise
                    seconds = _wait(e, attempt + 1)
                    status = getattr(e, "status", None)
                    reason = f"HTTP {status}" if status else "no answer"
                    print(f"Jev: {reason}, retrying in {seconds:.0f} s", flush=True)
                    self._sleep(seconds)
            usage = data.get("usage") or {}
            self.tokens += (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)
            out = probabilities(data, questions, self.names)
            self.answered += 1
            return out
        except TypeSafeError as e:
            error = JevAuthError if getattr(e, "status", None) in (401, 403) else JevError
            raise error(f"Jev failed: {e}") from e
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise JevError(f"Jev failed: {e}") from e
