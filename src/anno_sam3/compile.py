"""One text request that turns label.md into prompts.yaml."""

import os
import time
from dataclasses import asdict

import openai
import yaml

from anno_sam3 import config, files
from anno_sam3.config import Project, Prompts

NO_RETRY = {401, 403, 413}


class BadReply(ValueError):
    """The endpoint answered with something that cannot be used."""


def client(cfg: dict) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=cfg["base_url"], api_key=os.environ[cfg["key_env"]], timeout=cfg["timeout"], max_retries=0
    )


def _ask(client, cfg: dict, content: str) -> str:
    try:
        response = client.chat.completions.create(model=cfg["model"], messages=[{"role": "user", "content": content}])
        text = response.choices[0].message.content
    except (ValueError, AttributeError, IndexError, TypeError) as e:
        raise BadReply(f"phản hồi sai định dạng: {e}") from e
    if not text or not text.strip():
        raise BadReply("phản hồi rỗng")
    return text


def _parse(text: str, classes: dict[int, str]) -> Prompts:
    if "```" in text:
        text = text.split("```")[1].removeprefix("yaml").removeprefix("yml")
    try:
        return config.parse_prompts(yaml.safe_load(text), classes)
    except (yaml.YAMLError, ValueError) as e:
        raise BadReply(f"phản hồi không dùng được ({e}): {text.strip()[:200]}") from e


def compile_prompts(p: Project, client, force: bool = False, sleep=time.sleep) -> Prompts:
    if p.prompts_yaml.exists() and not force:
        raise FileExistsError(f"Đã có {p.prompts_yaml.name}; dùng --force để tạo lại")
    cfg = p.config["api"]
    classes = "\n".join(f"{i}: {name}" for i, name in p.classes.items())
    content = config.template("compile.md").replace("{classes}", classes)
    content = content.replace("{label}", p.label_md.read_text(encoding="utf-8"))
    for attempt in range(cfg["retries"] + 1):
        try:
            prompts = _parse(_ask(client, cfg, content), p.classes)
            break
        except (openai.OpenAIError, BadReply) as e:
            if getattr(e, "status_code", None) in NO_RETRY or attempt == cfg["retries"]:
                raise
            sleep(2 ** (attempt + 1))
    data = {
        "classes": {i: asdict(c) for i, c in prompts.classes.items()},
        "ignore_classes": prompts.ignore,
        "other": prompts.other,
    }
    files.write(p.prompts_yaml, yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=120))
    return prompts
