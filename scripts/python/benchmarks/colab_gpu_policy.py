"""Keep CUDA and Vulkan exclusive in benchmark children.

CUDA takes priority when both are requested. Explicit MIMIR_DISABLE_CUDA is
authoritative, matching run_mimir.sh; Vulkan-only measurements remain possible.
This module does not probe drivers, import frameworks, or change the launcher.
"""

GPU_RUNTIMES = ('cuda', 'vulkan', 'opencl')


def normalize_runtimes(runtimes):
    """Return unique valid runtimes with Vulkan removed when CUDA is present."""
    if isinstance(runtimes, (str, bytes)):
        raise ValueError('Expected a sequence of benchmark GPU runtimes')
    selected = list(runtimes)
    if len(set(selected)) != len(selected) or any(name not in GPU_RUNTIMES for name in selected):
        raise ValueError('Expected unique runtimes from cuda, vulkan, opencl')
    if 'cuda' in selected:
        selected = [name for name in selected if name != 'vulkan']
    return selected


def cuda_active(values):
    """Resolve CUDA enablement using the launcher's disable-flag precedence."""
    disabled = values.get('MIMIR_DISABLE_CUDA')
    if disabled is not None and str(disabled) != '':
        return str(disabled) == '0'
    requested = str(values.get('MIMIR_GPU_CUDA', '0'))
    if requested not in ('0', '1'):
        raise ValueError('MIMIR_GPU_CUDA must be 0 or 1')
    return requested == '1'


def environment(values):
    """Return a copy safe to launch, after any per-case overrides were merged."""
    result = dict(values)
    if cuda_active(result):
        # Set both: run_mimir.sh preserves an explicit MIMIR_DISABLE_* value.
        result.update(MIMIR_GPU_VULKAN='0', MIMIR_DISABLE_VULKAN='1')
    return result
