from typing import List, Any


def chunk(items: List[Any], size: int) -> List[List[Any]]:
    if size <= 0:
        raise ValueError("Batch size must be positive")
    return [items[i : i + size] for i in range(0, len(items), size)]
