# Source this file from bash before using the project.
export VAD_TOKEN_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PMV_ROOT="$VAD_TOKEN_ROOT/methods/dap"
export CAMPUS_ROOT="$VAD_TOKEN_ROOT/datasets/shanghaitech-capus"
export CAMPUS_MASK_ROOT="$CAMPUS_ROOT/test/mask"
export CAMPUS_FRAME_MASK="$CAMPUS_MASK_ROOT/test_frame_mask"
export CAMPUS_PIXEL_MASK="$CAMPUS_MASK_ROOT/test_pixel_mask"
export CAMPUS_MANIFEST="$CAMPUS_ROOT/test/metadata/manifest.jsonl"
export CAMPUS_PROMPT="$CAMPUS_ROOT/test/prompts/prompt_v5.txt"
export CAMPUS_PATH="$PMV_ROOT/inputs/shanghaitech-campus"
export QWEN3_VL_4B="$VAD_TOKEN_ROOT/models/Qwen3-VL-4B-Instruct"
export QWEN3_VL_8B="$VAD_TOKEN_ROOT/models/Qwen3-VL-8B-Instruct"
export PMV_MODEL="$QWEN3_VL_8B"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
