"""
darksnail.arc3: Bi-Hemispheric DarkSnail V2 + Gemma 4 31B Agent for ARC-AGI-3 Interactive Reasoning.

Flat compatibility facade re-exporting all public and internal symbols from the
decomposed acyclic sibling modules in exact original declaration order:
  arc3_primitives -> arc3_perception -> arc3_sheaf -> arc3_dreamer ->
  arc3_neural -> arc3_world_model -> arc3_agent
"""

from __future__ import annotations

import sys
import types
from typing import Any, Dict

from . import arc3_primitives as _arc3_primitives
from .arc3_primitives import (
    ActionKey,
    _CC2D_CACHE,
    _NDI_STRUCT_4,
    _NDI_STRUCT_8,
    _OATSE_SIBLING,
    _R4_DEFAULT_ENABLED_FLAGS,
    _SCIPY_LINEAR_SUM_ASSIGNMENT,
    _TROPICAL_2SYM_SLOPES,
    _blake2b_grid,
    _connected_components_2d,
    _extract_subframes_2d,
    _frame_to_2d_numpy,
    _local_patch_digest,
    _mask_clock_to_bg,
    _ndi,
    _r4_flag,
    compile_chrobak_normal_form,
    compute_basic_2sym_tropical_polynomials,
    compute_first_betti_cavities,
    compute_incremental_h1_obstruction,
    compute_petri_net_incidence_invariants,
    compute_restart_pomdp_threshold,
    compute_tarjan_scc,
    compute_tik_tangent_projector,
    hungarian_linear_assignment,
    solve_gfq_linear_system,
    step_rank2_so16_cayley_rotor,
    tropical_kleene_closure,
    tropical_min_plus_matmul,
)
from . import arc3_perception as _arc3_perception
from .arc3_perception import (
    CrossLevelGoalInvariantDistiller,
    TemporalClockContentSplitter,
    _DEFAULT_ROPE2D_MEDOID_POOLER,
    _MEDOID_EXTRACTION_CACHE,
    _RADIAL_PRIOR_CACHE,
    _TARGET_ALIGNMENT_CACHE,
    _TOPO_POTENTIAL_CACHE,
    compute_canvas_target_alignment,
    compute_marginal_wasserstein1_distance,
    compute_topological_invariants,
    compute_topological_symmetry_potential,
    extract_arc3_beltrami_medoids,
)
from . import arc3_sheaf as _arc3_sheaf
from .arc3_sheaf import (
    ContactEdge,
    ContactGraphSheaf,
    ContactNode,
    TropicalStateLatchSheaf,
    TropicalTransitionRule,
    _ContactNodeMap,
    _FSA_DEAD_OUTPUT,
    _FSA_DEAD_STATE,
    _fsa_sort_key,
    minimize_fsa_hopcroft,
    verify_fsa_equivalence_bfs,
)
from . import arc3_dreamer as _arc3_dreamer
from .arc3_dreamer import OnlineForwardOperatorDreamer, RelationalOperatorDreamer
from . import arc3_neural as _arc3_neural
from .arc3_neural import (
    Arc3AffectiveAmygdalaRouter,
    Arc3EpisodicBeltramiShell,
    Arc3HRMRecurrentCore,
    HRMRecurrentBlock,
    MagicNorm,
    TransitionRecord,
    _ORTHO_ENCODER_CACHE,
    _SPECTRAL_WEIGHT_CACHE,
)
from . import arc3_world_model as _arc3_world_model
from .arc3_world_model import DarkSnailArc3WorldModel
from . import arc3_agent as _arc3_agent
from .arc3_agent import DarkSnailArc3Agent

__all__ = [
    "tropical_min_plus_matmul",
    "tropical_kleene_closure",
    "solve_gfq_linear_system",
    "compute_petri_net_incidence_invariants",
    "compile_chrobak_normal_form",
    "hungarian_linear_assignment",
    "compute_basic_2sym_tropical_polynomials",
    "compute_tarjan_scc",
    "compute_restart_pomdp_threshold",
    "step_rank2_so16_cayley_rotor",
    "compute_tik_tangent_projector",
    "compute_first_betti_cavities",
    "compute_incremental_h1_obstruction",
    "compute_topological_invariants",
    "TemporalClockContentSplitter",
    "extract_arc3_beltrami_medoids",
    "compute_topological_symmetry_potential",
    "compute_marginal_wasserstein1_distance",
    "compute_canvas_target_alignment",
    "CrossLevelGoalInvariantDistiller",
    "ContactNode",
    "ContactEdge",
    "ContactGraphSheaf",
    "TropicalTransitionRule",
    "TropicalStateLatchSheaf",
    "minimize_fsa_hopcroft",
    "verify_fsa_equivalence_bfs",
    "RelationalOperatorDreamer",
    "OnlineForwardOperatorDreamer",
    "Arc3EpisodicBeltramiShell",
    "MagicNorm",
    "HRMRecurrentBlock",
    "Arc3HRMRecurrentCore",
    "Arc3AffectiveAmygdalaRouter",
    "TransitionRecord",
    "DarkSnailArc3WorldModel",
    "DarkSnailArc3Agent",
]

_SUBMODULES = (
    _arc3_primitives,
    _arc3_perception,
    _arc3_sheaf,
    _arc3_dreamer,
    _arc3_neural,
    _arc3_world_model,
    _arc3_agent,
)
_SYMBOL_OWNERS: Dict[str, types.ModuleType] = {}
for _submod in _SUBMODULES:
    for _attr in dir(_submod):
        if (
            not _attr.startswith("__")
            and not _attr.startswith("_arc3_")
            and _attr in globals()
            and _attr not in _SYMBOL_OWNERS
        ):
            _SYMBOL_OWNERS[_attr] = _submod


class _Arc3FacadeModule(types.ModuleType):
    """Forwards module-level attribute rebindings (e.g. `_ndi`, `_SCIPY_LINEAR_SUM_ASSIGNMENT`) to owning submodules."""

    _OWNERS: Dict[str, types.ModuleType] = _SYMBOL_OWNERS

    def __setattr__(self, name: str, value: Any) -> None:
        owner = type(self)._OWNERS.get(name)
        if owner is not None:
            setattr(owner, name, value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Arc3FacadeModule
