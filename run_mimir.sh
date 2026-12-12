#!/bin/bash

MPI_REQUESTED_RANKS=""
MPI_RANKS_SET=0
MPI_LAUNCHER="${MIMIR_MPI_LAUNCHER:-mpirun}"
declare -a MIMIR_ARGS=()

launcher_usage() {
	cat <<'EOF'
Usage: ./run_mimir.sh [launcher options] <mimir options>

Launcher options:
  --mpi-ranks N, --mpi N, --ddp-ranks N
      Start Mímir under mpirun -n N and split default OpenMP threads across ranks.
  --mpi-exec PATH
      MPI launcher executable (default: MIMIR_MPI_LAUNCHER or mpirun).
  --launcher-help
      Show this help.

Example:
  ./run_mimir.sh --mpi-ranks 2 --lua scripts/lua/training/train_causal_lm.lua -- --conf configs/causal_lm.json --ddp --viz

The training script must also enable DDP (for example, with --ddp or
training.ddp=true in its configuration).

CPU placement uses the allowed cpuset without binding the main thread.
OpenMP places list physical cores before SMT siblings. OMP_PROC_BIND, OMP_PLACES and GOMP_CPU_AFFINITY overrides are preserved.
MIMIR_CPU_AFFINITY=none leaves placement to OpenMP/the OS instead of setting it.
OMP_WAIT_POLICY defaults to passive; CPU-only benchmarks may request active.
EOF
}

while (($#)); do
	case "$1" in
		--launcher-help)
			launcher_usage
			exit 0
			;;
		--mpi-ranks|--mpi|--ddp-ranks)
			if [ -z "${2:-}" ] || [[ "$2" == --* ]]; then
				echo "Missing rank count after $1" >&2
				exit 2
			fi
			if [ "$MPI_RANKS_SET" -eq 1 ]; then
				echo "MPI rank count was specified more than once" >&2
				exit 2
			fi
			MPI_REQUESTED_RANKS="$2"
			MPI_RANKS_SET=1
			shift 2
			;;
		--mpi-ranks=*|--mpi=*|--ddp-ranks=*)
			if [ "$MPI_RANKS_SET" -eq 1 ]; then
				echo "MPI rank count was specified more than once" >&2
				exit 2
			fi
			MPI_REQUESTED_RANKS="${1#*=}"
			MPI_RANKS_SET=1
			shift
			;;
		--mpi-exec)
			if [ -z "${2:-}" ] || [[ "$2" == --* ]]; then
				echo "Missing executable path after --mpi-exec" >&2
				exit 2
			fi
			MPI_LAUNCHER="$2"
			shift 2
			;;
		--mpi-exec=*)
			MPI_LAUNCHER="${1#*=}"
			shift
			;;
		*)
			MIMIR_ARGS+=("$1")
			shift
			;;
	esac
done

if [ "$MPI_RANKS_SET" -eq 1 ]; then
	case "$MPI_REQUESTED_RANKS" in
		''|*[!0-9]*|0|1)
			echo "DDP requires an integer MPI rank count of at least 2: $MPI_REQUESTED_RANKS" >&2
			exit 2
			;;
	esac
	MPI_REQUESTED_RANKS=$((10#$MPI_REQUESTED_RANKS))
	if [ "$MPI_REQUESTED_RANKS" -lt 2 ]; then
		echo "DDP requires at least 2 MPI ranks" >&2
		exit 2
	fi
	for mpi_size_var in OMPI_COMM_WORLD_SIZE PMI_SIZE PMIX_SIZE MV2_COMM_WORLD_SIZE; do
		if [ -n "${!mpi_size_var:-}" ] && [ "${!mpi_size_var}" -gt 1 ] 2>/dev/null; then
			echo "Refusing to start nested MPI: already inside a $mpi_size_var=${!mpi_size_var} process group" >&2
			exit 2
		fi
	done
	if ! command -v "$MPI_LAUNCHER" >/dev/null 2>&1; then
		echo "MPI launcher not found: $MPI_LAUNCHER" >&2
		exit 127
	fi
fi

# GPU runtime switches (1=enabled, 0=disabled), applied when compiled and available.
# Notebook/runtime MIMIR_DISABLE_* overrides remain authoritative for CPU/TPU runs.
MIMIR_GPU_CUDA="${MIMIR_GPU_CUDA:-0}"
MIMIR_GPU_VULKAN="${MIMIR_GPU_VULKAN:-1}"
MIMIR_GPU_OPENCL="${MIMIR_GPU_OPENCL:-1}"
for runtime in CUDA VULKAN OPENCL; do
    enable_key="MIMIR_GPU_${runtime}"
    disable_key="MIMIR_DISABLE_${runtime}"
    case "${!enable_key}" in
        0|1) ;;
        *) echo "$enable_key must be 0 or 1" >&2; exit 2 ;;
    esac
    if [ -z "${!disable_key}" ]; then
        export "$disable_key=$((1-${!enable_key}))"
    fi
done

export MIMIR_ALLOCATOR_LOG=0
export MIMIR_ALLOCATOR_LOG_VERBOSE=0

# Global execution planner (override possible via environment).
export MIMIR_ENABLE_PLANNER="${MIMIR_ENABLE_PLANNER:-1}"
export MIMIR_PLANNER_MODE="${MIMIR_PLANNER_MODE:-cost}" # legacy | static | cost
export MIMIR_PLANNER_BUFFER_REUSE="${MIMIR_PLANNER_BUFFER_REUSE:-1}"
export MIMIR_PLANNER_FUSION="${MIMIR_PLANNER_FUSION:-1}"
export MIMIR_ENABLE_FUSION_TRAIN="${MIMIR_ENABLE_FUSION_TRAIN:-1}"
export MIMIR_RUNTIME_AUTOTUNE="${MIMIR_RUNTIME_AUTOTUNE:-1}"
export MIMIR_PLANNER_COST_MODEL="${MIMIR_PLANNER_COST_MODEL:-1}"
export MIMIR_PLANNER_DUMP="${MIMIR_PLANNER_DUMP:-0}"
export MIMIR_PLANNER_JSON="${MIMIR_PLANNER_JSON:-.mimir-spill/execution-plan.json}"
export MIMIR_PLANNER_DEVICE_RESIDENCY="${MIMIR_PLANNER_DEVICE_RESIDENCY:-1}"

export MIMIR_DATASET_PREFETCH=10

# OpenCL Rusticl (AMD/Mesa): activer automatiquement sur iGPU AMD.
# Override possible: RUSTICL_ENABLE=... ./run_mimir.sh
if [ -z "${RUSTICL_ENABLE:-}" ]; then
	export RUSTICL_ENABLE=radeonsi
fi

# Discover the process cpuset before OpenMP binds the initial thread. Python is
# optional: environments without it retain a portable nproc/OpenMP fallback.
MIMIR_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
NPROC=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 1)
MIMIR_CPU_PHYSICAL=0
MIMIR_CPU_PLACES=""
if command -v python3 >/dev/null 2>&1 && [ -r "$MIMIR_SCRIPT_DIR/scripts/python/modules/cpu_topology.py" ]; then
    IFS=$'\t' read -r topology_logical topology_physical topology_places < <(
        python3 "$MIMIR_SCRIPT_DIR/scripts/python/modules/cpu_topology.py" --shell 2>/dev/null)
    if [[ "$topology_logical" =~ ^[1-9][0-9]*$ ]] && [[ "$topology_physical" =~ ^[1-9][0-9]*$ ]]; then
        NPROC="$topology_logical"
        MIMIR_CPU_PHYSICAL="$topology_physical"
        MIMIR_CPU_PLACES="$topology_places"
    fi
fi
if [ "$MPI_RANKS_SET" -eq 1 ]; then
    MPI_WORLD_SIZE="$MPI_REQUESTED_RANKS"
else
    MPI_WORLD_SIZE="${OMPI_COMM_WORLD_SIZE:-${PMI_SIZE:-${PMIX_SIZE:-${MV2_COMM_WORLD_SIZE:-${SLURM_NTASKS:-1}}}}}"
fi
case "$MPI_WORLD_SIZE" in
    ''|*[!0-9]*|0) MPI_WORLD_SIZE=1 ;;
esac
MPI_WORLD_SIZE=$((10#$MPI_WORLD_SIZE))
if [ -z "${OMP_NUM_THREADS:-}" ]; then
    OMP_NUM_THREADS=$((NPROC / MPI_WORLD_SIZE))
    if [ "$OMP_NUM_THREADS" -lt 1 ]; then OMP_NUM_THREADS=1; fi
fi
export OMP_NUM_THREADS
# Explicit user placement is authoritative. Do not set OMP_PLACES alongside a
# GOMP_CPU_AFFINITY override, or force false over the user's OMP_PROC_BIND.
case "${MIMIR_CPU_AFFINITY:-auto}" in
    auto)
        if [ "$MPI_WORLD_SIZE" -eq 1 ] && [ -z "${OMP_PROC_BIND+x}${OMP_PLACES+x}${GOMP_CPU_AFFINITY+x}" ]; then
            # Binding the initial thread also pins subsequently created std::threads
            # (dataset workers, training, Viz) to its single CPU on Linux.
            export OMP_PROC_BIND=false
            export OMP_PLACES="${MIMIR_CPU_PLACES:-cores}"
        fi
        ;;
    none) ;;
    *) echo "MIMIR_CPU_AFFINITY must be auto or none" >&2; exit 2 ;;
esac
export OMP_SCHEDULE="${OMP_SCHEDULE:-static}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export OMP_NESTED=false
export OMP_MAX_ACTIVE_LEVELS=1
# Passive waiting avoids burning CPU/APU power while GPU or producer work runs.
# CPU-only workloads can explicitly select active; this is not a speed claim.
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-passive}"
export OMP_DYNAMIC=false
export MIMIR_CPU_LOGICAL_THREADS="$NPROC"
export MIMIR_CPU_PHYSICAL_CORES="$MIMIR_CPU_PHYSICAL"

# ROCm guard: sur certaines stacks AMD (ex: gfx90c + rocBLAS incomplet),
# l'initialisation peut terminer en IOT/core dump. Par défaut on garde
# Vulkan/CPU stables, et on n'active ROCm qu'en opt-in explicite.
if [ -z "${MIMIR_DISABLE_ROCM:-}" ]; then
	if [ "${MIMIR_FORCE_ROCM:-0}" = "1" ]; then
		export MIMIR_DISABLE_ROCM=0
	else
		export MIMIR_DISABLE_ROCM=1
	fi
fi

# Sortie concise par défaut. MIMIR_LAUNCH_VERBOSE=1 restaure le diagnostic
# complet du lanceur; MIMIR_CONSOLE_VERBOSE=1 restaure toutes les lignes du
# framework (les fichiers logs/*.log restent toujours complets).
if [ "${MIMIR_LAUNCH_VERBOSE:-0}" = "1" ]; then
	echo "Configuration OpenMP:"
	echo "  OMP_NUM_THREADS=$OMP_NUM_THREADS/$NPROC"
	echo "  OMP_PROC_BIND=${OMP_PROC_BIND:-runtime}"
	echo "  OMP_PLACES=${OMP_PLACES:-runtime}"
	echo "  OMP_SCHEDULE=$OMP_SCHEDULE"
	echo "  OMP_NESTED=$OMP_NESTED"
	echo "  OMP_MAX_ACTIVE_LEVELS=$OMP_MAX_ACTIVE_LEVELS"
	echo "  OMP_WAIT_POLICY=$OMP_WAIT_POLICY"
	echo "  OMP_DYNAMIC=$OMP_DYNAMIC"
	echo "  GOMP_CPU_AFFINITY=${GOMP_CPU_AFFINITY:-runtime}"
	echo "  CPU physical cores=$MIMIR_CPU_PHYSICAL logical threads=$NPROC"
	echo "  MIMIR_DISABLE_ROCM=$MIMIR_DISABLE_ROCM"
	echo "  RUSTICL_ENABLE=$RUSTICL_ENABLE"
else
	echo  "Mímir: threads=$OMP_NUM_THREADS/$NPROC mpi_ranks=$MPI_WORLD_SIZE rocm_disabled=$MIMIR_DISABLE_ROCM rusticl=$RUSTICL_ENABLE"
fi

# Lancer mimir, éventuellement sous MPI.
# Benchmarks may select another native Mímir entry point while retaining this
# exact runtime setup. Normal invocations keep the production executable.
MIMIR_COMMAND="${MIMIR_EXECUTABLE:-$MIMIR_SCRIPT_DIR/bin/mimir}"
if [ "$MPI_RANKS_SET" -eq 1 ]; then
	exec "$MPI_LAUNCHER" -n "$MPI_REQUESTED_RANKS" "$MIMIR_COMMAND" "${MIMIR_ARGS[@]}"
else
	exec "$MIMIR_COMMAND" "${MIMIR_ARGS[@]}"
fi
