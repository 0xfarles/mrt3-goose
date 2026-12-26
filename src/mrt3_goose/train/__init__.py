"""Teacher-forced JAX/Flax MRT3 forward pass, functional LoRA, and weight merge."""

from mrt3_goose.train.forward import (
    ForwardOutputs,
    MagentaRTA2AMicro,
    ParityReport,
    StreamingReferenceOutputs,
    build_a2a_encoder_decoder,
    compare_parallel_vs_streaming,
    compute_rvq_cross_entropy_loss,
    init_a2a_params,
    load_depthformer_params_from_checkpoint,
    streaming_teacher_forced_reference,
    teacher_forced_forward,
)
from mrt3_goose.train.lora import (
    LoRAConfig,
    LoRAPair,
    apply_lora_deltas,
    count_lora_parameters,
    find_lora_targets,
    init_lora_params,
    load_lora_safetensors,
    merge_lora_to_safetensors,
    save_lora_safetensors,
)

__all__ = [
    "ForwardOutputs",
    "LoRAConfig",
    "LoRAPair",
    "MagentaRTA2AMicro",
    "ParityReport",
    "StreamingReferenceOutputs",
    "apply_lora_deltas",
    "build_a2a_encoder_decoder",
    "compare_parallel_vs_streaming",
    "compute_rvq_cross_entropy_loss",
    "count_lora_parameters",
    "find_lora_targets",
    "init_a2a_params",
    "init_lora_params",
    "load_depthformer_params_from_checkpoint",
    "load_lora_safetensors",
    "merge_lora_to_safetensors",
    "save_lora_safetensors",
    "streaming_teacher_forced_reference",
    "teacher_forced_forward",
]
