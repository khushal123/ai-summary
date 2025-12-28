import json
from collections import Counter
from datetime import datetime
from typing import Dict, List, Any
import logging

Ticket = Dict[str, Any]


def load_tickets(path: str) -> List[Ticket]:
    logger = logging.getLogger(__name__)
    logger.info(f"Loading tickets from {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} tickets")
    return data


def compute_stats(tickets: List[Ticket]) -> Dict[str, Any]:
    logger = logging.getLogger(__name__)
    logger.debug("Computing deterministic stats for tickets")
    priorities = Counter(t.get("priority") for t in tickets)
    statuses = Counter(t.get("status") for t in tickets)
    by_customer = Counter(t.get("customer_id") for t in tickets)

    messages_per_ticket: Dict[int, int] = {}
    for t in tickets:
        messages_per_ticket[t.get("id")] = len(t.get("conversation", []))

    created_dates: List[datetime] = []
    for t in tickets:
        try:
            created_dates.append(datetime.strptime(t.get("created_at"), "%Y-%m-%d %H:%M:%S"))
        except Exception:
            pass

    summary_samples: List[Dict[str, Any]] = []
    for t in tickets:
        convo = t.get("conversation", [])
        first_msg = convo[0]["message"] if convo else ""
        last_msg = convo[-1]["message"] if convo else ""
        summary_samples.append({
            "id": t.get("id"),
            "priority": t.get("priority"),
            "status": t.get("status"),
            "summary": t.get("summary"),
            "first_message": first_msg,
            "last_message": last_msg,
        })

    return {
        "priority_counts": dict(priorities),
        "status_counts": dict(statuses),
        "tickets_by_customer": dict(by_customer),
        "messages_per_ticket": messages_per_ticket,
        "created_dates": [d.isoformat() for d in created_dates],
        "summary_samples": summary_samples,
    }


def stats_for_batch(tickets: List[Ticket]) -> Dict[str, Any]:
    return compute_stats(tickets)
