# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RL after VSFT: GRPO and on-policy distillation (OPD) for Qwen3-Omni, Gemma-4 and Nemotron (see rl/README.md).

One cycle = prompts -> student rollouts -> judge rewards (GRPO) or teacher token scores (OPD) -> policy update.
`python -m rl.run --config configs/rl/<grpo|opd>_<backbone>.yaml --cycle N` submits one cycle.
"""

SCHEMA_VERSION = 1

