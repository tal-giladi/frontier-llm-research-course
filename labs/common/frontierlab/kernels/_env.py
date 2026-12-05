"""Choose how Triton runs, BEFORE anything imports ``triton`` (Module 21).

Triton decides at decoration time (``@triton.jit``) whether a kernel is compiled for a GPU or run by
the interpreter: ``triton.runtime.jit.jit`` returns an ``InterpretedFunction`` when the environment
variable ``TRITON_INTERPRET`` is ``1`` (``triton/knobs.py``, ``runtime.interpret``, Triton 3.8). So the
variable must be set before the first ``@triton.jit`` in the process runs.

The rule used by every Module 21 lab and test:

* ``TRITON_INTERPRET`` already set by you  -> left alone (set it to ``0`` on a GPU to force compiling).
* no CUDA device                            -> set to ``1``: kernels run on the CPU through the
                                               interpreter (NumPy, one program at a time).
* a CUDA device                             -> left unset: kernels are compiled for the GPU.

Importing ``frontierlab.kernels`` imports this module first. If you write your own script, either
import ``frontierlab.kernels`` before ``triton``, or set the variable in the shell:
``TRITON_INTERPRET=1 python my_script.py``.

Triton itself is optional for the rest of the course: :data:`HAS_TRITON` is ``False`` when it is not
installed, and only the kernel modules need it.
"""

from __future__ import annotations

import importlib.util
import os
import sys


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


if "TRITON_INTERPRET" not in os.environ and not _cuda_available():
    os.environ["TRITON_INTERPRET"] = "1"

HAS_TRITON: bool = importlib.util.find_spec("triton") is not None
INTERPRET: bool = os.environ.get("TRITON_INTERPRET", "0").lower() in ("1", "true", "on", "yes")
DEVICE: str = "cpu" if INTERPRET or not _cuda_available() else "cuda"

# Triton already imported by someone else with a different setting: warn, because the kernels in this
# package would then be decorated in the wrong mode.
if HAS_TRITON and "triton" in sys.modules and INTERPRET and not _cuda_available():
    try:
        from triton import knobs as _knobs
        if not _knobs.runtime.interpret:
            print("frontierlab.kernels: triton was imported before TRITON_INTERPRET was set; "
                  "kernels will not run on this CPU. Import frontierlab.kernels first.", file=sys.stderr)
    except Exception:  # noqa: BLE001
        pass
