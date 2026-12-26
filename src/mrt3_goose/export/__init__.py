"""Gate 4 LoRA merge, Hello A2A `.mlxfn` export, and ear-first batch A/B evaluation."""

from mrt3_goose.export.batch_eval import (
    EvalClipResult,
    EvalModelSpec,
    EvalRendererProtocol,
    EvalRenderSettings,
    MlxfnA2ARenderer,
    build_ab_eval_html,
    mix_guitar_and_accomp,
    run_batch_eval,
)
from mrt3_goose.export.merge_export import (
    ExportSignature,
    ExportSummary,
    inspect_reference_export_signature,
    merge_and_export_mlxfn,
    resolve_export_signature,
)

__all__ = [
    "EvalClipResult",
    "EvalModelSpec",
    "EvalRenderSettings",
    "EvalRendererProtocol",
    "ExportSignature",
    "ExportSummary",
    "MlxfnA2ARenderer",
    "build_ab_eval_html",
    "inspect_reference_export_signature",
    "merge_and_export_mlxfn",
    "mix_guitar_and_accomp",
    "resolve_export_signature",
    "run_batch_eval",
]
