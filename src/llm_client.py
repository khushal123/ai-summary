import time
import random
from typing import List, Dict, Any
import logging

from openai import OpenAI, APIError, RateLimitError


class LLMClient:
    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        timeout_seconds: int = 60,
        use_mock: bool = False,
        max_retries: int = 4,
        retry_base_delay: float = 1.0,
        fallback_on_rate_limit: bool = True,
    ) -> None:
        self.model = model
        self.use_mock = use_mock
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.fallback_on_rate_limit = fallback_on_rate_limit
        if not use_mock:
            self.client = OpenAI(api_key=api_key, base_url=api_url)
        else:
            self.client = None
        self.logger = logging.getLogger(__name__)

    def _rate_limit_placeholder(self) -> str:
        return (
            "Rate-limited: Unable to generate this section within current limits. "
            "Please retry later or reduce concurrency."
        )

    def _log_headers(self, headers: Any) -> None:
        try:
            # Log response headers at INFO for visibility
            self.logger.info("Response headers:")
            for k, v in headers.items():
                self.logger.info(f"  {k}: {v}")
        except Exception as e:
            self.logger.debug(f"Unable to log headers: {e}")

    def _post_chat(self, messages: List[Dict[str, str]]) -> str:
        if self.use_mock:
            self.logger.debug(
                "LLMClient._post_chat: mock mode returning canned response"
            )
            return "Mock response"
        attempt = 0
        self.logger.info("LLMClient._post_chat: sending chat completion request")
        while True:
            try:
                raw = self.client.chat.completions.with_raw_response.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.3,
                    timeout=self.timeout_seconds,
                )
                self._log_headers(getattr(raw, "headers", {}))
                response = raw.parse()
                self.logger.debug("LLMClient._post_chat: received response")
                return response.choices[0].message.content
            except RateLimitError as e:
                self.logger.warning(f"RateLimitError on attempt {attempt}: {e}")
                if attempt >= self.max_retries:
                    if self.fallback_on_rate_limit:
                        self.logger.error(
                            "Retries exhausted; returning rate-limit placeholder"
                        )
                        return self._rate_limit_placeholder()
                    raise
                delay = self.retry_base_delay * (2**attempt) + random.uniform(0, 0.5)
                self.logger.info(f"Retrying after {delay:.2f}s due to rate limit")
                time.sleep(delay)
                attempt += 1
            except APIError as e:
                status = getattr(e, "status_code", None)
                # Try to log headers from error response if available
                err_resp = getattr(e, "response", None)
                if err_resp is not None:
                    self._log_headers(getattr(err_resp, "headers", {}))
                if status == 429 and attempt < self.max_retries:
                    delay = self.retry_base_delay * (2**attempt) + random.uniform(
                        0, 0.5
                    )
                    self.logger.info(
                        f"HTTP 429 on attempt {attempt}, retrying after {delay:.2f}s"
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                self.logger.error(f"APIError (status={status}) without retry: {e}")
                if status == 429 and self.fallback_on_rate_limit:
                    self.logger.error(
                        "Retries exhausted on 429; returning rate-limit placeholder"
                    )
                    return self._rate_limit_placeholder()
                raise

    def summarize_batch(self, batch_id: int, batch_stats: Dict[str, Any]) -> str:
        if self.use_mock:
            self.logger.info(f"Summarize batch {batch_id}: mock mode")
            return (
                f"Batch {batch_id} themes: payment issues, auth resets, minor UI.\n"
                f"Importance: Addresses high-priority outages and repetitive friction points.\n"
                f"Notes: This is a mock summary used when API is disabled."
            )
        self.logger.info(f"Summarize batch {batch_id}: calling LLM")
        system = {
            "role": "system",
            "content": (
                "You are an assistant generating human-friendly summaries for support leaders. "
                "Only explain ticket importance and extract themes. Do not compute numbers."
            ),
        }
        transparency_note = (
            "AI Transparency:\n"
            "- Batching is required because the ticket list can exceed context limits.\n"
            "- AI is used here to explain importance and extract themes; deterministic stats (counts, filtering) were computed outside the AI.\n"
        )
        user = {
            "role": "user",
            "content": (
                f"{transparency_note}\n"
                f"Given this batch's deterministic stats and samples, write a short, human-friendly partial summary (3-5 bullets).\n"
                f"Avoid numbers; prefer qualitative themes and stakeholder-friendly phrasing.\n\n"
                f"Batch ID: {batch_id}\n"
                f"Deterministic stats (precomputed, do not recalc):\n"
                f"- Priority counts: {batch_stats.get('priority_counts')}\n"
                f"- Status counts: {batch_stats.get('status_counts')}\n"
                f"- Tickets by customer: {batch_stats.get('tickets_by_customer')}\n"
                f"- Messages per ticket: {batch_stats.get('messages_per_ticket')}\n\n"
                f"Ticket samples (summary, first/last messages):\n"
                + "\n".join(
                    [
                        (
                            f"• #{s['id']} [{s['priority']}/{s['status']}] — {s['summary']}\n"
                            f"  First: {s['first_message']}\n"
                            f"  Last: {s['last_message']}"
                        )
                        for s in batch_stats.get("summary_samples", [])
                    ]
                )
            ),
        }
        return self._post_chat([system, user])

    def compose_final_summary(
        self, partial_summaries: List[str], global_stats: Dict[str, Any]
    ) -> str:
        if self.use_mock:
            self.logger.info("Compose final summary: mock mode")
            joined = "\n".join(partial_summaries)
            return (
                "Executive Summary (mock):\n"
                + joined
                + "\n\n"
                + "Overall: Focus on reliability (payments/API) and polish (UI/typos)."
            )
        self.logger.info(f"Compose final summary: {len(partial_summaries)} partials")
        system = {
            "role": "system",
            "content": (
                "You produce a concise weekly report for non-technical stakeholders. "
                "Use provided partial summaries; do not compute numbers."
            ),
        }
        transparency_note = (
            "AI Transparency:\n"
            "- Final call uses partial summaries to control cost and avoid raw ticket reprocessing.\n"
            "- AI is used to craft a coherent narrative; deterministic metrics were computed outside the AI.\n"
        )
        user = {
            "role": "user",
            "content": (
                f"{transparency_note}\n"
                "Compose a 6-10 bullet executive summary using the partial summaries below. "
                "Keep language clear and stakeholder-focused. Avoid numbers; refer qualitatively to trends.\n\n"
                f"Global deterministic stats (for context only; do not restate numerically):\n"
                f"- Priority counts: {global_stats.get('priority_counts')}\n"
                f"- Status counts: {global_stats.get('status_counts')}\n"
                f"- Tickets by customer: {global_stats.get('tickets_by_customer')}\n\n"
                "Partial summaries:\n" + "\n\n".join(partial_summaries)
            ),
        }
        return self._post_chat([system, user])
