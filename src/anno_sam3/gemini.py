"""Gemini Decision as a box filter: REST through urllib, 8 crops per request, rate limits waited out."""

import base64
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from anno_sam3.config import Project, Prompts
from anno_sam3.geometry import Box
from anno_sam3.judge import JudgeError, JudgeFatal, ask_cached, crop, document, png, signature

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
WAIT = 30  # seconds, times the attempt number


class GeminiError(JudgeError):
    """A Gemini request failed after its retries, or could not be retried."""


class GeminiAuthError(GeminiError, JudgeFatal):
    """Gemini rejected the API key (HTTP 401/403)."""


class GeminiHttpError(Exception):
    """The server answered with an error status (None: the connection itself failed)."""

    def __init__(self, status: int | None):
        super().__init__(f"HTTP {status}" if status else "connection lost")
        self.status = status


def _retryable(status: int | None) -> bool:
    return status is None or status == 429 or status >= 500


class Gemini:
    def __init__(
        self,
        cfg: dict,
        prompts: Prompts,
        post: Callable[[dict], dict] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.cfg = cfg
        self.tokens = 0
        self.answered = 0
        self.names = [c.name for c in prompts.classes.values()] + ["other"]
        self.document = document(prompts)
        self.signature = signature("gemini", cfg["model"], prompts)
        self._post = post or self._http
        self._sleep = sleep

    def ask(self, p: Project, path: Path, boxes: list[Box]) -> list[dict[str, float]]:
        """Probability per class name and `other`, one dict per box, in the order of `boxes`."""
        return ask_cached(p, path, boxes, ".gemini.json", self.signature, self._send)

    def _http(self, body: dict) -> dict:
        request = urllib.request.Request(
            URL,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": os.environ.get(self.cfg["key_env"], "")},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.cfg["timeout"]) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            raise GeminiHttpError(e.code) from None  # the body may echo the request: never keep it
        except (OSError, ValueError) as e:  # URLError, timeouts, resets, a reply that is not JSON
            raise GeminiHttpError(None) from e

    def _call(self, body: dict) -> dict:
        retries = self.cfg["retries"]
        for attempt in range(retries + 1):
            try:
                return self._post(body)
            except GeminiHttpError as e:
                if e.status in (401, 403):
                    raise GeminiAuthError(f"Gemini failed: {e}") from None
                if not _retryable(e.status) or attempt == retries:
                    raise GeminiError(f"Gemini failed: {e}") from None
                self._sleep(WAIT * (attempt + 1))
        raise AssertionError("unreachable")

    def _send(self, image: Image.Image, boxes: list[Box]) -> list[dict[str, float]]:
        content: list[dict] = [{"type": "text", "text": self.document}]
        questions = {}
        for j, box in enumerate(boxes):
            key = f"c{j}"
            criteria = {n: f"The red rectangle of image {key} holds: {n}." for n in self.names}
            question = f"What is inside the red rectangle of image {key}?"
            listing = "\n".join(f"{k}: {v}" for k, v in criteria.items())
            content += [
                {"type": "image", "data": base64.b64encode(png(crop(image, box))).decode(), "mime_type": "image/png"},
                {"type": "text", "text": f"{question}\n{listing}"},
            ]
            questions[key] = {"type": "choice", "instructions": question, "criteria": criteria}
        data = self._call({"model": self.cfg["model"], "input": content, "questions": questions})
        try:
            usage = data.get("usage") or {}
            self.tokens += usage.get("total_input_tokens") or usage.get("input_tokens") or 0
            out = [
                {n: float(data["answers"][key]["probabilities"].get(n, 0.0)) for n in self.names} for key in questions
            ]
            self.answered += 1
            return out
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise GeminiError(f"Gemini reply has the wrong shape: {type(e).__name__}") from None
