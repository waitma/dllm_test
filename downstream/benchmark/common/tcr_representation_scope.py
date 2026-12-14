"""TCR representation scope selected on 2026-10-29.

Import from evaluation/publication entrypoints; inspect with
``python -m downstream.benchmark.common.tcr_representation_scope`` from repo root.
Historical task identifiers must not be reused for the two paper protocols.
"""

RETIRED_TASKS = frozenset({"t2a", "t2b", "t3broad", "t3deep"})
PAPER_TASKS = ("tcrvalid-paper", "sceptr-paper")
SCOPE_MESSAGE = (
    "Legacy TCR clustering/local few-shot protocols were retired on 2026-10-29. "
    "Use the TCR-VALID and SCEPTR paper protocols after their alignment checks; "
    "see downstream/tasks/TCR_T2_CLUSTERING.md and TCR_T3_REPRESENTATION.md."
)


def require_current_task(task):
    """Reject retired protocols before loading a model or creating task output."""
    if task in RETIRED_TASKS:
        raise ValueError(SCOPE_MESSAGE)


if __name__ == "__main__":
    print("Current TCR representation protocols: " + ", ".join(PAPER_TASKS))
