from typing import Callable, List, Optional

from ..core.target import current_target
from ..ir.graph import Graph, OutputNode
from ..ir.ops import Matmul
from .policy.default import DefaultPolicy, TCPolicy
from .policy.hint import TileDict


def _policy(main_graph: Graph, force_fusion: bool = False):
    arch = current_target().arch
    is_tensorcore = False
    output_nodes = []
    for node in main_graph.nodes:
        if isinstance(node, Matmul):
            is_tensorcore = True
        elif isinstance(node, OutputNode):
            output_nodes.append(node)
    cls = TCPolicy if is_tensorcore else DefaultPolicy
    return cls(output_nodes, arch, force_fusion=force_fusion, flat_graph=main_graph)


def search_tiling(
    main_graph: Graph,
    topk: int,
    force_fusion: bool = False,
    accept: Optional[Callable[[TileDict], bool]] = None,
    repair: Optional[Callable[[TileDict], bool]] = None,
) -> List[Graph]:
    """The policy's top ``topk`` tilings; ``accept`` drops candidates before truncation.

    A tiling whose tile maps disagree -- a reduction held whole against a loop that walks
    its dim (``schedule.conflicts``) -- has a kernel only once it is repaired. ``repair``
    is asked about every candidate of a graph that can have such a conflict: it attaches
    the repairs of the candidate's conflicts (``TileDict.repairs``) and says whether the
    candidate stays; a candidate whose tile maps disagree whatever is carried
    (``TileDict.unresolved``) is handed to it as well, to be turned down with that reason.
    Without ``repair``, the tilings with a conflict are left out. ``accept`` is asked
    first."""
    return _policy(main_graph, force_fusion).emit_config(topk, accept=accept, repair=repair)


def probe_conflicts(main_graph: Graph) -> tuple:
    """The conflicts (``schedule.conflicts.TileConflict``) of the finest tiling of
    ``main_graph``, every reduction one element a step: what its loops have to carry."""
    return _policy(main_graph).probe_conflicts()
