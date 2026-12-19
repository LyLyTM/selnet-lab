"""selnet-lab: mo phong selection networks (arXiv:2612.27521)."""

from .core import (  # noqa: F401
    KNOWN_G,
    KNOWN_MEDIAN,
    KNOWN_SORT,
    KNOWN_U,
    alekseev_lb,
    apply_network,
    batcher,
    bubble_select,
    depth,
    exact_bfs,
    extreme_paths,
    greedy,
    halver_weights,
    image,
    is_selector,
    local_search,
    lower_bound_g,
    lower_bound_u,
    median_lower_bound,
    median_weights,
    penalty,
    prune,
    tournament_max,
)

__version__ = "0.1.0"
