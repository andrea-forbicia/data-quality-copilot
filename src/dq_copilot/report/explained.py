"""Add the LLM's explanations to a report: shared by the CLI and the API."""

from dq_copilot.llm.call_log import CallLog
from dq_copilot.llm.client import OllamaClient
from dq_copilot.llm.explain import PROMPT_NAME, explain_violations
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.report.report import Report
from dq_copilot.settings import Settings


def add_explanations(
    report: Report, settings: Settings, client: OllamaClient | None = None
) -> Report:
    """Return the report with the LLM's explanations of its failed rules.

    Raises ``LlmError`` if no valid explanation comes back.
    """
    prompt = load_prompt(
        settings.prompts_dir, PROMPT_NAME, settings.explain_prompt_version
    )
    explanation = explain_violations(
        client or OllamaClient(settings),
        prompt,
        report,
        settings.max_attempts,
        CallLog(settings.llm_log_path),
    )
    return report.model_copy(update={"explanations": explanation.explanations})
