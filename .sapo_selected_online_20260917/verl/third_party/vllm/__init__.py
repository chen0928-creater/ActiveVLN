# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from importlib.metadata import PackageNotFoundError, version

from packaging import version as vs

from verl.utils.import_utils import is_sglang_available


def get_version(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


package_name = "vllm"
package_version = get_version(package_name)
vllm_version = None

if package_version is None:
    if not is_sglang_available():
        raise ValueError("vLLM is not installed and SGLang is unavailable.")
elif vs.parse(package_version) >= vs.parse("0.7.0"):
    # vLLM has native SPMD support from 0.6.6.post2 onward. ActiveVLN pins
    # vLLM 0.8.3, so use the public vLLM implementation directly.
    from vllm import LLM, LLMEngine
    from vllm.distributed import parallel_state
else:
    raise ValueError(
        f"vLLM version {package_version} is unsupported by this ActiveVLN environment; "
        "version 0.7.0 or newer is required."
    )

__all__ = ["LLM", "LLMEngine", "get_version", "parallel_state"]
