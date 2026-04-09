from typing import Dict, Optional, Sequence


def map_layers(
    num_teacher_blocks: Optional[int] = None,
    num_student_blocks: Optional[int] = None,
    student_anchor_blocks: Optional[Sequence[int]] = None,
    **legacy_kwargs,
) -> Dict[int, int]:
    """Map student anchor blocks to teacher blocks with monotonic depth scaling.

    Args:
        num_teacher_blocks: Number of teacher transformer blocks.
        num_student_blocks: Number of student transformer blocks.
        student_anchor_blocks: Student block ids in `[0, num_student_blocks - 1]`.

    Returns:
        Dict[int, int]: Mapping `{student_block: teacher_block}`.
    """

    # Keep backward compatibility with the earlier scaffold while moving to the v5 names.
    if num_teacher_blocks is None:
        num_teacher_blocks = legacy_kwargs.get("num_teacher_layers")
    if num_student_blocks is None:
        num_student_blocks = legacy_kwargs.get("num_student_layers")
    if student_anchor_blocks is None:
        student_anchor_blocks = legacy_kwargs.get("student_anchor_layers")

    if num_teacher_blocks is None or num_student_blocks is None or student_anchor_blocks is None:
        raise ValueError("map_layers requires teacher blocks, student blocks, and student anchor blocks.")
    if num_teacher_blocks <= 0:
        raise ValueError("num_teacher_blocks must be positive.")
    if num_student_blocks <= 0:
        raise ValueError("num_student_blocks must be positive.")

    if num_student_blocks == 1:
        if any(block_id != 0 for block_id in student_anchor_blocks):
            raise ValueError("The only valid student block is 0 when num_student_blocks == 1.")
        return {0: num_teacher_blocks - 1}

    mapped_blocks: Dict[int, int] = {}
    for block_id in student_anchor_blocks:
        if block_id < 0 or block_id >= num_student_blocks:
            raise ValueError(
                f"Student anchor block {block_id} is out of range for {num_student_blocks} student blocks."
            )

        mapped = round(block_id * (num_teacher_blocks - 1) / (num_student_blocks - 1))
        mapped_blocks[int(block_id)] = int(mapped)

    return mapped_blocks


def block_to_hidden_idx(block_id: int) -> int:
    """Convert a transformer block id to the Hugging Face hidden_states index.

    `hidden_states[0]` is the embedding output, so block `0` lives at index `1`.
    """

    if block_id < 0:
        raise ValueError("block_id must be non-negative.")
    return block_id + 1
