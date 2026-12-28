"""Compact view of a dataset profile, written as JSON for the LLM prompt.

The full ``DatasetProfile`` stays exact for the rule engine and the report. This
view only changes how the profile is shown to the model, so it can evolve with
the prompts without touching the profile itself:

- percentages are rounded;
- types are logical types (``integer``, ``datetime``, ...; ``other`` if none),
  the same names the ``type`` rule uses;
- long text values are truncated, NaN and infinity are written as text;
- most frequent values are left out when no value repeats (for example an ID);
- empty fields are left out.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict

from dq_copilot.logical_types import Value, json_safe
from dq_copilot.profiling.profile import ColumnProfile, DatasetProfile

PCT_DECIMALS = 2
MAX_TEXT_LENGTH = 80
ELLIPSIS = "…"
OTHER_TYPE = "other"


class LlmValueCount(BaseModel):
    """A value and how many rows contain it."""

    model_config = ConfigDict(frozen=True)

    value: Value
    count: int


class LlmColumn(BaseModel):
    """One column as the LLM sees it. Fields set to None are not written."""

    model_config = ConfigDict(frozen=True)

    name: str
    type: str
    null_pct: float
    distinct: int
    min: Value | None = None
    max: Value | None = None
    top_values: list[LlmValueCount] | None = None
    examples: list[Value] | None = None


class LlmProfile(BaseModel):
    """The whole dataset as the LLM sees it."""

    model_config = ConfigDict(frozen=True)

    rows: int
    columns: list[LlmColumn]

    def to_json(self) -> str:
        """The view as JSON with no extra whitespace and no empty fields."""
        return self.model_dump_json(exclude_none=True)


def shorten(value: Any, max_length: int) -> Any:
    """Truncate a value longer than ``max_length`` as text; leave others unchanged.

    A long list or struct becomes text too: one cell must not fill the prompt.
    """
    value = json_safe(value)
    if isinstance(value, list | dict) and len(str(value)) > max_length:
        value = str(value)
    if isinstance(value, str) and len(value) > max_length:
        return value[: max_length - len(ELLIPSIS)] + ELLIPSIS
    return value


def column_view(column: ColumnProfile, max_length: int = MAX_TEXT_LENGTH) -> LlmColumn:
    """Build the compact view of one column."""
    # A top count of 1 means no value repeats: the "most frequent" values are
    # then an arbitrary sample and would only waste tokens.
    repeats = any(vc.count > 1 for vc in column.top_values)
    top_values = [
        LlmValueCount(value=shorten(vc.value, max_length), count=vc.count)
        for vc in column.top_values
    ]
    examples = [shorten(v, max_length) for v in column.examples]
    return LlmColumn(
        name=column.name,
        type=column.logical_type or OTHER_TYPE,
        null_pct=round(column.null_pct, PCT_DECIMALS),
        distinct=column.distinct_count,
        min=json_safe(column.min),  # only numeric or temporal: nothing to truncate
        max=json_safe(column.max),
        top_values=top_values if repeats else None,
        examples=examples or None,
    )


def to_llm_view(
    profile: DatasetProfile, max_text_length: int = MAX_TEXT_LENGTH
) -> LlmProfile:
    """Build the compact view of a profile."""
    return LlmProfile(
        rows=profile.row_count,
        columns=[column_view(c, max_text_length) for c in profile.columns],
    )


def to_llm_json(profile: DatasetProfile, max_text_length: int = MAX_TEXT_LENGTH) -> str:
    """Return the compact view as JSON with no extra whitespace."""
    return to_llm_view(profile, max_text_length).to_json()
