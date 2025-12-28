import argparse
import os
import logging
from pathlib import Path

from src.config import Settings
from src.processing import load_tickets
from src.llm_client import LLMClient
from src.summarizer import summarize_in_batches


def main():
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)
    parser = argparse.ArgumentParser(
        description="Weekly AI-assisted support summary generator"
    )
    parser.add_argument(
        "--input", default="data/tickets.json", help="Path to tickets JSON"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Batch size for LLM processing"
    )
    parser.add_argument("--model", default=None, help="Model name (OpenAI-compatible)")
    parser.add_argument(
        "--api-url", default=None, help="API base URL (OpenAI-compatible)"
    )
    parser.add_argument("--api-key", default=None, help="API key")
    parser.add_argument(
        "--mock", action="store_true", help="Use mock summaries (no API calls)"
    )
    parser.add_argument(
        "--out", default="output/weekly_report.md", help="Output report path"
    )
    args = parser.parse_args()

    settings = Settings(
        api_url=args.api_url,
        api_key=args.api_key,
        model=args.model,
        batch_size=args.batch_size,
        use_mock=args.mock,
    )
    logger.info("Settings initialized")
    logger.info(f"API URL: {settings.api_url}")
    logger.info(f"Model: {settings.model}")
    logger.info(f"Batch size: {settings.batch_size}")
    logger.info(f"Max concurrency: {settings.max_concurrency}")
    logger.info(f"Mock mode: {settings.use_mock}")
    if not settings.use_mock:
        settings.validate()

    tickets = load_tickets(args.input)
    logger.info(f"Loaded {len(tickets)} tickets")

    llm = LLMClient(
        api_url=settings.api_url,
        api_key=settings.api_key or "",
        model=settings.model,
        use_mock=settings.use_mock,
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
        retry_base_delay=settings.retry_base_delay,
        fallback_on_rate_limit=settings.fallback_on_rate_limit,
    )

    logger.info("Starting batch summarization")
    result = summarize_in_batches(
        tickets,
        settings.batch_size,
        llm,
        max_workers=settings.max_concurrency,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Weekly Support Summary\n\n")
        f.write("## Executive Report\n\n")
        f.write(result["final"] + "\n\n")
        f.write("## Deterministic Metrics (computed outside LLM)\n\n")
        gs = result["global_stats"]
        f.write(f"- Priority counts: {gs.get('priority_counts')}\n")
        f.write(f"- Status counts: {gs.get('status_counts')}\n")
        f.write(f"- Tickets by customer: {gs.get('tickets_by_customer')}\n\n")
        f.write("## Partial Summaries\n\n")
        for i, p in enumerate(result["partials"], start=1):
            f.write(f"### Batch {i}\n\n{p}\n\n")
    logger.info(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
