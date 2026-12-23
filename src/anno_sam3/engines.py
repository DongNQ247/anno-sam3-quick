"""Build the box filter that `judge.engine` names."""

import os

from anno_sam3 import agent as agent_cli
from anno_sam3 import config
from anno_sam3.agent_judge import AgentJudge
from anno_sam3.config import Project, Prompts
from anno_sam3.judge import Judge, JudgeError, JudgeFatal


def _key(cfg: dict) -> None:
    if not os.environ.get(cfg["key_env"]):
        raise ValueError(f"{cfg['key_env']} is not set: run anno-sam3 init")


def make(p: Project, prompts: Prompts, rules: str | None = None) -> Judge | None:
    """The configured box filter; None when `judge.engine` is none."""
    section = config.judge_config(p)
    engine = section["engine"]
    if engine not in config.JUDGE_ENGINES:
        raise ValueError(f"invalid judge.engine '{engine}': choose one of {', '.join(config.JUDGE_ENGINES)}")
    if engine == "none":
        return None
    if engine in config.HTTP_JUDGES:
        _key(section[engine])
    if engine == "jev":
        from anno_sam3.jev import Jev

        return Jev(section["jev"], prompts)
    if engine == "gemini":
        from anno_sam3.gemini import Gemini

        return Gemini(section["gemini"], prompts)
    agent = section["agent"]
    if engine not in agent["commands"]:
        raise ValueError(f"judge.engine '{engine}' is not in judge.agent.commands: {', '.join(agent['commands'])}")
    cfg = {"engine": engine, "timeout": agent["timeout"], "retries": agent["retries"], "commands": agent["commands"]}

    def ask(prompt: str, files: dict[str, bytes]) -> str:
        try:
            return agent_cli.ask(cfg, prompt, files, section="judge", hide=config.hidden_keys(p))
        except agent_cli.AgentNotFound as e:
            raise JudgeFatal(str(e)) from e
        except agent_cli.AgentError as e:
            raise JudgeError(str(e)) from e

    return AgentJudge(cfg, prompts, p.label_md.read_text(encoding="utf-8") if rules is None else rules, ask)
