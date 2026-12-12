"""Curated and full-factorial sweeps of discrete run_mimir.sh controls."""
from itertools import product
import hashlib
import json


PLANNER_MODES = ('legacy', 'static', 'cost')
PLANNER_FLAGS = (
    'MIMIR_ENABLE_PLANNER',
    'MIMIR_PLANNER_BUFFER_REUSE',
    'MIMIR_PLANNER_FUSION',
    'MIMIR_ENABLE_FUSION_TRAIN',
    'MIMIR_RUNTIME_AUTOTUNE',
    'MIMIR_PLANNER_COST_MODEL',
    'MIMIR_PLANNER_DUMP',
    'MIMIR_PLANNER_DEVICE_RESIDENCY',
)
GPU_FLAGS = {
    'cuda': 'MIMIR_GPU_CUDA',
    'vulkan': 'MIMIR_GPU_VULKAN',
    'opencl': 'MIMIR_GPU_OPENCL',
}
PLANNER_OPTION_NAMES = {
    'MIMIR_PLANNER_BUFFER_REUSE': 'buffer_reuse',
    'MIMIR_PLANNER_FUSION': 'fusion',
    'MIMIR_ENABLE_FUSION_TRAIN': 'fusion_train',
    'MIMIR_RUNTIME_AUTOTUNE': 'runtime_autotune',
    'MIMIR_PLANNER_COST_MODEL': 'cost_model',
    'MIMIR_PLANNER_DUMP': 'planner_dump',
    'MIMIR_PLANNER_DEVICE_RESIDENCY': 'device_residency',
}
WAIT_POLICIES = ('active', 'passive')
DEFAULT_WAIT_POLICY = 'passive'
RECOMMENDED_FLAGS = {
    'MIMIR_PLANNER_BUFFER_REUSE': 1,
    'MIMIR_PLANNER_FUSION': 1,
    'MIMIR_ENABLE_FUSION_TRAIN': 1,
    'MIMIR_RUNTIME_AUTOTUNE': 1,
    'MIMIR_PLANNER_COST_MODEL': 1,
    'MIMIR_PLANNER_DUMP': 0,
    'MIMIR_PLANNER_DEVICE_RESIDENCY': 1,
}


def full_factorial(validated_runtimes):
    """Yield every meaningful discrete combination for the validated host.

    Runtime flags for unavailable backends are held off: enabling a runtime that
    was not validated would turn a benchmark result into an initialization test.
    CUDA takes precedence over Vulkan for this benchmark protocol: Vulkan is
    removed from the entire pool, including rows that later disable CUDA.
    Continuous/hardware-specific settings such as thread count and CPU affinity
    are fixed by the notebook's common host protocol, not multiplied here.
    """
    runtimes = _validated_runtimes(validated_runtimes)

    dimensions = (
        tuple(product((0, 1), repeat=len(runtimes))),
        (0, 1),  # planner enabled
        PLANNER_MODES,
        *((0, 1) for _ in PLANNER_FLAGS[1:]),
        WAIT_POLICIES,
    )
    for values in product(*dimensions):
        runtime_values, planner_enabled, mode, *remaining = values
        flags = dict(zip(PLANNER_FLAGS[1:], remaining[:-1]))
        wait_policy = remaining[-1]
        enabled_runtimes = [runtime for runtime, enabled in zip(runtimes, runtime_values)
                            if enabled]
        yield _configuration(enabled_runtimes, planner_enabled, mode,
                             flags, wait_policy)


def _validated_runtimes(validated_runtimes):
    """Keep validated backends in a safe, deterministic CUDA-first pool."""
    runtimes = tuple(validated_runtimes)
    if len(set(runtimes)) != len(runtimes) or any(runtime not in GPU_FLAGS for runtime in runtimes):
        raise ValueError('Expected unique validated runtimes from cuda, vulkan, opencl')
    if 'cuda' in runtimes:
        return ('cuda',) + tuple(runtime for runtime in runtimes
                                 if runtime not in ('cuda', 'vulkan'))
    return runtimes


def _configuration(enabled_runtimes, planner_enabled, mode, flags, wait_policy,
                   allow_cpu_fallback=None, cpu_isa='auto', shared_memory='auto'):
    enabled_runtimes = _validated_runtimes(enabled_runtimes)
    environment = {name: '0' for name in GPU_FLAGS.values()}
    environment.update({GPU_FLAGS[runtime]: '1' for runtime in enabled_runtimes})
    for runtime, flag in GPU_FLAGS.items():
        environment['MIMIR_DISABLE_' + runtime.upper()] = str(
            1 - int(environment[flag]))
    environment.update({name: str(value) for name, value in flags.items()})
    environment.update(
        MIMIR_ENABLE_PLANNER=str(int(planner_enabled)),
        MIMIR_PLANNER_MODE=mode,
        MIMIR_CPU_ISA=cpu_isa,
        MIMIR_GPU_SHARED_MEMORY=shared_memory,
        OMP_WAIT_POLICY=wait_policy,
    )
    if allow_cpu_fallback is not None:
        environment['MIMIR_DISABLE_CPU'] = str(int(not allow_cpu_fallback))
    options = dict(
        planner_mode=mode,
        planner_enabled=bool(planner_enabled),
        **{option: bool(int(environment[flag]))
           for flag, option in PLANNER_OPTION_NAMES.items()},
    )
    if allow_cpu_fallback is not None:
        options['allow_cpu_fallback'] = allow_cpu_fallback
    identity = json.dumps(environment, sort_keys=True, separators=(',', ':'))
    configuration_id = hashlib.sha256(identity.encode()).hexdigest()[:12]
    environment['MIMIR_PLANNER_JSON'] = '.mimir-spill/execution-plan-' + configuration_id + '.json'
    return dict(configuration_id=configuration_id, environment=environment,
                mimir_options=options)


def recommended(validated_runtimes):
    """Return a compact baseline plus one-factor-at-a-time diagnostic matrix.

    The baseline enables the validated runtimes admitted by the CUDA/Vulkan
    exclusion policy and uses the launcher's production-oriented settings.
    Each remaining row changes one planner,
    runtime, or wait-policy choice. ISA and Vulkan shared-memory diagnostics
    are bounded one-factor variants, preserving the common FP32 workload.
    The exhaustive matrix retains its existing planner/runtime/wait dimensions;
    its CPU ISA and shared-memory policies stay on auto.
    """
    runtimes = _validated_runtimes(validated_runtimes)
    cases = []
    seen = set()

    def add(enabled_runtimes, planner_enabled=True, mode='cost',
            flags=None, wait_policy=DEFAULT_WAIT_POLICY,
            cpu_isa='auto', shared_memory='auto'):
        selected_flags = dict(RECOMMENDED_FLAGS)
        if flags:
            selected_flags.update(flags)
        allow_cpu_fallback = True if runtimes and not enabled_runtimes else None
        config = _configuration(enabled_runtimes, planner_enabled, mode,
                                selected_flags, wait_policy, allow_cpu_fallback,
                                cpu_isa, shared_memory)
        if config['configuration_id'] not in seen:
            seen.add(config['configuration_id'])
            cases.append(config)

    add(runtimes)
    add(runtimes, planner_enabled=False)
    for mode in ('legacy', 'static'):
        add(runtimes, mode=mode)
    for flag, default in RECOMMENDED_FLAGS.items():
        add(runtimes, flags={flag: 1 - default})
    add(runtimes, wait_policy='active')
    if 'vulkan' in runtimes:
        # This option has a mapped-memory implementation only in Vulkan.
        # A validated Vulkan API is a prerequisite; actual UMA eligibility is
        # still checked by the native device, not inferred here.
        add(runtimes, shared_memory='off')

    runtime_selections = [[]]
    runtime_selections.extend([[runtime] for runtime in runtimes])
    for enabled in runtime_selections:
        add(enabled)
    # Compare the CPU-only auto case above against a portable dispatcher
    # restriction. Forcing scalar in a GPU-only case would measure no CPU
    # kernels at all. This does not convert the shared FP32 workload.
    add([], cpu_isa='scalar')
    return cases


def select(profile, validated_runtimes):
    """Select the recommended matrix by default or retain exhaustive coverage."""
    if profile == 'recommended':
        return recommended(validated_runtimes)
    if profile == 'full':
        return full_factorial(validated_runtimes)
    raise ValueError("profile must be 'recommended' or 'full'")


def configuration_count(validated_runtimes):
    """Return the number of cases without materializing the factorial matrix."""
    runtimes = _validated_runtimes(validated_runtimes)
    return (2 ** (len(runtimes) + len(PLANNER_FLAGS)) *
            len(PLANNER_MODES) * len(WAIT_POLICIES))


def recommended_configuration_count(validated_runtimes):
    """Return the compact matrix size for this host's validated runtimes."""
    return len(recommended(validated_runtimes))
