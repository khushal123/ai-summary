from typing import List, Dict, Any
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from .llm_client import LLMClient
from .processing import stats_for_batch, compute_stats
from .batching import chunk


def summarize_in_batches(
    tickets: List[Dict[str, Any]],
    batch_size: int,
    llm: LLMClient,
    max_workers: int = 3,
) -> Dict[str, Any]:
    logger = logging.getLogger(__name__)
    batches = chunk(tickets, batch_size)
    logger.info(f"Summarizer: {len(batches)} batch(es) with batch_size={batch_size}")
    batch_stats_list: List[Dict[str, Any]] = []
    for batch in batches:
        logger.debug("Summarizer: computing deterministic stats for batch")
        batch_stats_list.append(stats_for_batch(batch))

    partials_map: Dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        logger.info(f"Summarizer: submitting {len(batch_stats_list)} batch summarize jobs (max_workers={max_workers})")
        futures = {
            executor.submit(llm.summarize_batch, i + 1, batch_stats_list[i]): i + 1
            for i in range(len(batch_stats_list))
        }
        for future in as_completed(futures):
            batch_id = futures[future]
            try:
                partial = future.result()
                logger.debug(f"Summarizer: received partial summary for batch {batch_id}")
                partials_map[batch_id] = partial
            except Exception as e:
                logger.error(f"Summarizer: batch {batch_id} failed with {e}; inserting placeholder")
                partials_map[batch_id] = (
                    "Rate-limited or error: This batch summary could not be generated. "
                    "Please retry later."
                )

    partials = [partials_map[i + 1] for i in range(len(batch_stats_list))]

    logger.info("Summarizer: computing global deterministic stats")
    global_stats = compute_stats(tickets)
    logger.info("Summarizer: composing final executive summary")
    final = llm.compose_final_summary(partials, global_stats)

    return {
        "partials": partials,
        "final": final,
        "global_stats": global_stats,
    }
