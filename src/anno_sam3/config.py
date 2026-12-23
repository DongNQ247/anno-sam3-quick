"""Project paths, configuration and classes."""

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import yaml

from anno_sam3 import files

TEMPLATES = Path(__file__).parent / "templates"


def _merge_targets(node: yaml.MappingNode) -> list[yaml.MappingNode]:
    targets: list[yaml.MappingNode] = []
    for key_node, value_node in node.value:
        if key_node.tag != "tag:yaml.org,2002:merge":
            continue
        items = value_node.value if isinstance(value_node, yaml.SequenceNode) else [value_node]
        targets.extend(item for item in items if isinstance(item, yaml.MappingNode))
    return targets


def _names_nodes(root: yaml.MappingNode, seen: set[int]) -> list[yaml.MappingNode]:
    if id(root) in seen:
        return []
    seen.add(id(root))
    direct: yaml.Node | None = None
    for key_node, value_node in root.value:
        if (
            isinstance(key_node, yaml.ScalarNode)
            and key_node.tag == "tag:yaml.org,2002:str"
            and key_node.value == "names"
        ):
            direct = value_node
    if direct is not None:
        return [direct] if isinstance(direct, yaml.MappingNode) else []
    found: list[yaml.MappingNode] = []
    for target in _merge_targets(root):
        found.extend(_names_nodes(target, seen))
    return found


def _check_names_keys(loader: yaml.SafeLoader, node: yaml.MappingNode, seen: set[int]) -> None:
    if id(node) in seen:
        return
    seen.add(id(node))
    keys: set = set()
    for key_node, _ in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            continue
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in keys
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found unhashable key ({exc})",
                key_node.start_mark,
            ) from None
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"duplicate key {key!r}",
                key_node.start_mark,
            )
        keys.add(key)
        if type(key) is not int or key < 0:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"class id {key!r} must be an integer >= 0",
                key_node.start_mark,
            )
    for target in _merge_targets(node):
        _check_names_keys(loader, target, seen)


def _load_data_yaml(text: str):
    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
        if root is None:
            return None
        if isinstance(root, yaml.MappingNode):
            checked: set[int] = set()
            for names_node in _names_nodes(root, set()):
                _check_names_keys(loader, names_node, checked)
        return loader.construct_document(root)
    finally:
        loader.dispose()


class Project:
    def __init__(self, root: Path, from_dotenv: Iterable[str] = ()):
        self.root = Path(root)
        self.from_dotenv: frozenset[str] = frozenset(from_dotenv)
        self.images = self.root / "datasets/images"
        self.labels = self.root / "datasets/labels"
        self.data_yaml = self.root / "datasets/data.yaml"
        self.label_md = self.root / "label.md"
        self.prompts_yaml = self.root / "prompts.yaml"
        self.config_path = self.root / "config.json"
        self.cache = self.root / "work/cache"
        self.errors = self.root / "work/errors"
        self.preview = self.root / "work/preview"

    @cached_property
    def config(self) -> dict:
        data = json.loads(self.config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("cannot read config.json: expected a JSON object")
        return data

    @cached_property
    def classes(self) -> dict[int, str]:
        try:
            text = self.data_yaml.read_text(encoding="utf-8")
            data = _load_data_yaml(text)
        except (UnicodeDecodeError, yaml.YAMLError) as e:
            reason = " ".join(str(e).split())
            raise ValueError(f"cannot read datasets/data.yaml: {reason}") from None
        if not isinstance(data, dict) or "names" not in data:
            raise ValueError("cannot read datasets/data.yaml: missing 'names' mapping or list")
        names = data["names"]
        if isinstance(names, dict):
            raw = dict(names)
        elif isinstance(names, list):
            raw = dict(enumerate(names))
        else:
            raise ValueError("cannot read datasets/data.yaml: 'names' must be a mapping or list")
        seen: set[str] = set()
        for class_id, name in raw.items():
            if type(class_id) is not int or class_id < 0:
                raise ValueError(f"cannot read datasets/data.yaml: class id {class_id!r} must be an integer >= 0")
            if not _text(name):
                raise ValueError(f"cannot read datasets/data.yaml: class {class_id} name must be a non-empty string")
            if name == "other":
                raise ValueError("cannot read datasets/data.yaml: no class may be named other")
            if name in seen:
                raise ValueError(f"cannot read datasets/data.yaml: duplicate class name {name!r}")
            seen.add(name)
        return raw


def template(name: str) -> str:
    return (TEMPLATES / name).read_text(encoding="utf-8")


def init(root: Path) -> tuple[list[str], list[str]]:
    """Create the folders and the missing files; return (created, kept) file names."""
    p = Project(root)
    folders = (p.images, p.labels, p.root / "models", p.cache, p.errors, p.preview)
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    kept: list[str] = []
    for path in (p.config_path, p.label_md, p.data_yaml):
        name = path.relative_to(p.root).as_posix()
        (created if files.write_new(path, template(path.name)) else kept).append(name)
    return created, kept


@dataclass
class ClassPrompt:
    name: str
    sam3: list[str]
    describe: str


@dataclass
class Prompts:
    classes: dict[int, ClassPrompt]
    ignore: list[int]
    other: str


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def parse_prompts(data: dict, classes: dict[int, str]) -> Prompts:
    if not isinstance(data, dict) or not isinstance(data.get("classes"), dict):
        raise ValueError("prompts.yaml needs a classes section")
    entries = data["classes"]
    if not all(type(k) is int for k in entries) or set(entries) != set(classes):
        raise ValueError(f"classes must hold exactly the class ids of data.yaml: {sorted(classes)}")
    parsed = {}
    for i, name in classes.items():
        entry = entries[i]
        if not isinstance(entry, dict) or entry.get("name") != name:
            raise ValueError(f"class {i}: name must be {name!r}")
        if name == "other":
            raise ValueError("no class may be named other")
        if "jev" in entry and "describe" not in entry:
            raise ValueError(f"class {name}: jev is now describe (edit prompts.yaml or run compile --force)")
        phrases = entry.get("sam3")
        raw_describe = entry.get("describe")
        describe = "" if raw_describe is None else raw_describe
        if not isinstance(phrases, list) or len(phrases) > 4 or not all(map(_text, phrases)):
            raise ValueError(f"class {name}: sam3 must be 0-4 non-empty strings")
        if not isinstance(describe, str):
            raise ValueError(f"class {name}: describe must be a string")
        parsed[i] = ClassPrompt(name, list(dict.fromkeys(phrases)), describe)
    raw_ignore = data.get("ignore_classes")
    ignore = [] if raw_ignore is None else raw_ignore
    if not isinstance(ignore, list) or not all(type(i) is int and i in classes for i in ignore):
        raise ValueError("ignore_classes must be a list of class ids from data.yaml")
    if not _text(data.get("other")):
        raise ValueError("other must be a non-empty string")
    return Prompts(parsed, list(ignore), data["other"])


def load_prompts(p: Project) -> Prompts:
    if not p.prompts_yaml.exists():
        raise ValueError("no prompts.yaml: run anno-sam3 compile")
    try:
        data = yaml.safe_load(p.prompts_yaml.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"cannot read prompts.yaml: {e}") from e
    return parse_prompts(data, p.classes)


def checkpoint_path(p: Project) -> Path:
    """SAM3_CHECKPOINT (`~` expanded, relative to the project), else models/sam3.pt."""
    value = os.environ.get("SAM3_CHECKPOINT")
    if not value:
        return p.root / "models/sam3.pt"
    return p.root / Path(value).expanduser()  # an absolute path replaces the root


HTTP_JUDGES = {
    "jev": ("model", "key_env", "timeout", "retries"),
    "gemini": ("model", "key_env", "timeout", "retries"),
}
AGENT_ENGINES = ("claude", "codex", "agy")
AGENT_KEYS = ("timeout", "retries", "commands")
JUDGE_ENGINES = ("none", *HTTP_JUDGES, *AGENT_ENGINES)
FIX = "add it as in the template (templates/config.json) or run anno-sam3 init again"


def key_names(p: Project) -> set[str]:
    """HTTP judge `key_env` names from config.json and the template; never raises."""
    tpl = json.loads(template("config.json"))["judge"]
    names = {tpl[name]["key_env"] for name in HTTP_JUDGES}
    try:
        cfg = p.config
    except (OSError, ValueError):
        return names
    judge_cfg = cfg.get("judge")
    if isinstance(judge_cfg, dict):
        for name in HTTP_JUDGES:
            entry = judge_cfg.get(name)
            if isinstance(entry, dict):
                key_env = entry.get("key_env")
                if isinstance(key_env, str) and key_env:
                    names.add(key_env)
    legacy_jev = cfg.get("jev")
    if isinstance(legacy_jev, dict):
        key_env = legacy_jev.get("key_env")
        if isinstance(key_env, str) and key_env:
            names.add(key_env)
    return names


def hidden_keys(p: Project) -> set[str]:
    """Judge key_env names loaded from .env that must not reach an agent CLI."""
    return key_names(p) & p.from_dotenv


def _require_section(section, name: str, keys: tuple[str, ...], note: str = "") -> dict:
    if not isinstance(section, dict):
        raise ValueError(f"config.json is missing {name}{note}: {FIX}")
    for key in keys:
        if key not in section:
            raise ValueError(f"config.json is missing {name}.{key}: {FIX}")
    return section


def sam3_config(p: Project) -> dict:
    """The `sam3` section of config.json, checked for its required keys."""
    return _require_section(p.config.get("sam3"), "sam3", ("device",))


def compile_config(p: Project) -> dict:
    """The `compile` section of config.json; a project made before it existed gets the template's."""
    section = p.config.get("compile")
    if section is None or section == {}:
        return json.loads(template("config.json"))["compile"]
    return _require_section(section, "compile", ("engine", "timeout", "retries", "commands"))


def judge_config(p: Project) -> dict:
    """The `judge` section of config.json, checked for the parts the chosen engine needs.

    An old `jev` section is explained, and so is a hand-written section with a missing part."""
    section = p.config.get("judge")
    if section is None:
        raise ValueError(
            "config.json has the old jev section: remove it and add a judge section as in the template "
            '(templates/config.json, "engine": "none" turns the judge off), or run anno-sam3 init again'
        )
    if not isinstance(section, dict) or "engine" not in section:
        raise ValueError(f"config.json is missing judge.engine: {FIX}")
    engine = section["engine"]
    if isinstance(engine, str) and engine in HTTP_JUDGES:
        _require_section(section.get(engine), f"judge.{engine}", HTTP_JUDGES[engine], f" (judge.engine is '{engine}')")
    elif isinstance(engine, str) and engine in AGENT_ENGINES:
        _require_section(section.get("agent"), "judge.agent", AGENT_KEYS, f" (judge.engine is '{engine}')")
    return section
