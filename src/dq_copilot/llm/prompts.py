"""Load versioned prompts from ``prompts/`` and turn them into chat messages.

Each prompt version is a folder with these files::

    prompts/<name>/<version>/system.md   fixed instructions
    prompts/<name>/<version>/user.md     the data of one request
    prompts/<name>/<version>/retry.md    optional: asks to fix an invalid answer
    prompts/<name>/<version>/final.md    optional: ends the tool phase and asks
                                         for the structured answer

All files are ``string.Template`` texts: ``$profile`` is a placeholder filled by
the caller, and ``$$`` writes a literal dollar sign. A change to a prompt is a new
version folder; old versions stay, so runs with different versions can be compared
and every logged call names the exact prompt it used.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from string import Template

from dq_copilot.llm.client import Message

NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
VERSION_PATTERN = re.compile(r"v[1-9][0-9]*")
SYSTEM_FILE = "system.md"
USER_FILE = "user.md"
RETRY_FILE = "retry.md"
FINAL_FILE = "final.md"


class PromptError(Exception):
    """A prompt is missing, malformed, or filled with the wrong values."""


@dataclass(frozen=True)
class Prompt:
    """One version of a prompt: system and user templates, and an optional retry."""

    name: str
    version: str
    system: Template
    user: Template
    retry: Template | None = None
    final: Template | None = None

    @property
    def id(self) -> str:
        """Name and version, for example ``propose_rules/v1``; written in the logs."""
        return f"{self.name}/{self.version}"

    @property
    def placeholders(self) -> set[str]:
        """Names of the values the system and user templates expect."""
        return set(self.system.get_identifiers()) | set(self.user.get_identifiers())

    def _check_values(self, expected: set[str], values: dict[str, str]) -> None:
        # Every placeholder must get a value and every value must have a
        # placeholder: a typo on either side is an error, not an empty field.
        missing = expected - values.keys()
        unexpected = values.keys() - expected
        if missing or unexpected:
            raise PromptError(
                f"{self.id}: missing values {sorted(missing)}, "
                f"unexpected values {sorted(unexpected)}"
            )

    def messages(self, **values: str) -> list[Message]:
        """Fill the templates and return the system and user messages."""
        self._check_values(self.placeholders, values)
        return [
            {"role": "system", "content": self.system.substitute(values)},
            {"role": "user", "content": self.user.substitute(values)},
        ]

    def retry_message(self, **values: str) -> Message:
        """Fill the retry template and return it as a user message."""
        if self.retry is None:
            raise PromptError(f"{self.id}: no {RETRY_FILE}")
        self._check_values(set(self.retry.get_identifiers()), values)
        return {"role": "user", "content": self.retry.substitute(values)}

    def final_message(self, **values: str) -> Message:
        """Fill the final template and return it as a user message."""
        if self.final is None:
            raise PromptError(f"{self.id}: no {FINAL_FILE}")
        self._check_values(set(self.final.get_identifiers()), values)
        return {"role": "user", "content": self.final.substitute(values)}


def _read_template(path: Path) -> Template:
    try:
        template = Template(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PromptError(f"prompt file not found: {path}") from None
    # A lone "$" (for example a regex end anchor) would only fail when the
    # template is filled; check it when the prompt is loaded instead.
    if not template.is_valid():
        raise PromptError(f"{path}: invalid placeholder, write $$ for a literal $")
    return template


def load_prompt(prompts_dir: Path, name: str, version: str) -> Prompt:
    """Read one version of a prompt from ``prompts_dir``."""
    # Name and version become a path: accept only simple names, never "../".
    if not NAME_PATTERN.fullmatch(name):
        raise PromptError(f"invalid prompt name: {name!r}")
    if not VERSION_PATTERN.fullmatch(version):
        raise PromptError(f"invalid prompt version: {version!r} (expected v1, v2, ...)")
    folder = prompts_dir / name / version
    retry_path = folder / RETRY_FILE
    final_path = folder / FINAL_FILE
    return Prompt(
        name=name,
        version=version,
        system=_read_template(folder / SYSTEM_FILE),
        user=_read_template(folder / USER_FILE),
        retry=_read_template(retry_path) if retry_path.exists() else None,
        final=_read_template(final_path) if final_path.exists() else None,
    )
