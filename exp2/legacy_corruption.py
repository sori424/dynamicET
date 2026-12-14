"""Recovered two-box corruption for raw BOXES discovery prompts."""

import random
import re
import string
from typing import Sequence

_ASSIGN = re.compile(r"Box\s+([A-Z])\s+contains\s+the\s+([A-Za-z][\w-]*)\.", re.I)
_SWAP = re.compile(r"Swap\s+the\s+items\s+of\s+Box\s+([A-Z])\s+and\s+Box\s+([A-Z])\.", re.I)
_QUESTION = re.compile(r"Question:\s+Which\s+item\s+does\s+Box\s+([A-Z])\s+contain\?", re.I)
_STEM = re.compile(r"(?:Answer:\s*)?Box\s+([A-Z])\s+contains\s+the\s*$", re.I)


def _parse(prompt):
    assignments = _ASSIGN.findall(prompt)
    swap = _SWAP.search(prompt)
    question = _QUESTION.search(prompt)
    if len(assignments) != 2 or not swap or not question:
        raise ValueError("legacy_randomized requires two assignments, a swap and a question.")
    (a, first), (b, second) = assignments
    boxes = (a.upper(), b.upper())
    query = question[1].upper()
    stem = _STEM.search(prompt)
    if (a.upper() == b.upper() or set(boxes) != {x.upper() for x in swap.groups()}
            or query not in boxes or (stem and stem[1].upper() != query)):
        raise ValueError("Inconsistent two-box swap or query.")
    return boxes, first, second, boxes.index(query)


def randomized_sources(prompts: Sequence[str], objects: Sequence[str], seed: int) -> list[str]:
    """Sample in assignment order, including when the clean swap is reversed."""
    rows = [_parse(prompt) for prompt in prompts]
    # The archived loader prepended first and then second objects across the batch.
    pool = list(dict.fromkeys([r[1] for r in rows] + [r[2] for r in rows] + list(objects)))
    rng = random.Random(seed)
    sources = []
    for prompt, (boxes, first, second, query_index) in zip(prompts, rows):
        labels = rng.sample([x for x in string.ascii_uppercase if x not in boxes], 2)
        candidates = [x for x in pool if x not in (first, second)]
        if len(candidates) < 2:
            raise ValueError("Need two distinct replacement objects.")
        pairs = iter(zip(labels, rng.sample(candidates, 2)))
        source = _ASSIGN.sub(lambda _: "Box {} contains the {}.".format(*next(pairs)), prompt)
        source = _SWAP.sub("Swap the items of Box {} and Box {}.".format(*labels), source, count=1)
        source = _QUESTION.sub(
            f"Question: Which item does Box {labels[query_index]} contain?", source, count=1
        )
        sources.append(_STEM.sub("Answer:", source, count=1))
    return sources
