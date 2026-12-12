#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
static=OFF
headless=OFF
build_only=0
baremetal=0
firmware=bios
args=()
while (($#)); do
  case "$1" in
    --static) static=ON ;;
    --headless) headless=ON ;;
    --build-only) build_only=1 ;;
    --baremetal) baremetal=1 ;;
    --firmware)
      [[ $# -ge 2 ]] || { echo "Valeur manquante pour --firmware" >&2; exit 1; }
      firmware="$2"; shift ;;
    --) shift; args+=("$@"); break ;;
    --build-help)
      cat <<'HELP'
Usage: run.sh [--static] [--headless] [--baremetal] [--build-only] [--] [options Arcade]
  --static      Executable Linux entierement statique (archives .a requises).
  --headless    Entrainement/evaluation/tests sans SFML ni affichage.
  --build-only  Compiler sans lancer le jeu.
  --baremetal   Construire Arcade et son runtime x86_64 sans OS, puis lancer QEMU.
  --firmware bios|uefi|loader  Demarrage QEMU (defaut bios) ou export Multiboot2.
  --build-help  Afficher cette aide de compilation.
Le mode graphique Linux --static requiert SFML 3 et ses dependances statiques,
y compris OpenGL/X11. --baremetal utilise le runtime autonome et le rendu CPU.
MIMIR_ARCADE_BUILD_DIR : dossier de compilation ; MIMIR_BUILD_JOBS : parallelisme.
HELP
      exit 0 ;;
    *) args+=("$1") ;;
  esac
  shift
done
if ((baremetal)); then
  baremetal_args=(--build-dir "${MIMIR_ARCADE_BUILD_DIR:-$root/build-arcade-baremetal}" --firmware "$firmware")
  if ((build_only)); then baremetal_args+=(--build-only); fi
  exec python3 "$root/examples/arcade/baremetal/build.py" "${baremetal_args[@]}" -- "${args[@]}"
fi
suffix=""
[[ "$static" == OFF ]] || suffix+="-static"
[[ "$headless" == OFF ]] || suffix+="-headless"
build_dir="${MIMIR_ARCADE_BUILD_DIR:-$root/build-evolution$suffix}"
backend=SFML
sfml=ON
if [[ "$headless" == ON ]]; then backend=NONE; sfml=OFF; fi
static_args=()
if [[ "$static" == ON ]]; then
  static_args+=(-DENABLE_SCRIPTING_JS=OFF -DENABLE_SCRIPTING_RUST=OFF -DENABLE_MPI=OFF)
fi
cmake -S "$root" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release -DMIMIR_BUILD_ARCADE_GAME=ON \
  -DMIMIR_ARCADE_STATIC="$static" -DMIMIR_ARCADE_HEADLESS="$headless" \
  -DMIMIR_ARCADE_SOFTWARE_VIDEO=OFF -DMIMIR_ARCADE_DATA_DIR="$root/examples/arcade" \
  -DMIMIR_VIZ_BACKEND="$backend" -DENABLE_SFML="$sfml" \
  -DENABLE_VULKAN=OFF -DENABLE_OPENCL=OFF -DENABLE_CUDA=OFF -DENABLE_ROCM=OFF \
  -DMIMIR_AUTO_DETECT_GPU_BACKENDS=OFF -DENABLE_SCRIPTING_CSHARP=OFF \
  -DMIMIR_RUNTIME_OUTPUT_DIRECTORY="$build_dir/bin" "${static_args[@]}"
cmake --build "$build_dir" --target mimir_arcade -j "${MIMIR_BUILD_JOBS:-2}"
if ((build_only)); then
  printf 'Executable : %s\n' "$build_dir/bin/mimir_arcade"
  exit 0
fi
export OMP_NUM_THREADS=1
export MIMIR_RUNTIME_AUTOTUNE=0
export MIMIR_DISABLE_VULKAN=1 MIMIR_DISABLE_OPENCL=1 MIMIR_DISABLE_CUDA=1 MIMIR_DISABLE_ROCM=1
exec "$build_dir/bin/mimir_arcade" "${args[@]}"
