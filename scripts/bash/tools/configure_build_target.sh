#!/usr/bin/env bash
# Sourced by config.sh: select the output platform before configuring dependencies.

build_host_arch() {
  case "$(uname -m)" in
    x86_64|amd64) printf x86_64 ;;
    aarch64|arm64) printf aarch64 ;;
    riscv64) printf riscv64 ;;
    *) uname -m ;;
  esac
}

build_target_table() {
  printf '%-3s %-23s %-10s %s\n' '#' 'Sortie' 'Archi' 'Plateforme'
  printf '%-3s %-23s %-10s %s\n' 1 'Programme OS hôte' "$(build_host_arch)" 'Compilateur local'
  printf '%-3s %-23s %-10s %s\n' 2 'Programme Linux' x86_64 'Natif ou SDK Linux croisé'
  printf '%-3s %-23s %-10s %s\n' 3 'Programme Linux' aarch64 'Natif ou SDK Linux croisé'
  printf '%-3s %-23s %-10s %s\n' 4 'Programme Linux' riscv64 'Natif ou SDK Linux croisé'
  printf '%-3s %-23s %-10s %s\n' 5 'Machine brute BIOS' x86_64 'PC Intel / AMD'
  printf '%-3s %-23s %-10s %s\n' 6 'Machine brute UEFI' x86_64 'PC Intel / AMD'
  printf '%-3s %-23s %-10s %s\n' 7 'Firmware brut' aarch64 'QEMU virt / BSP ARM64'
  printf '%-3s %-23s %-10s %s\n' 8 'Firmware brut' riscv64 'QEMU virt / BSP RISC-V'
  printf '%-3s %-23s %-10s %s\n' 9 'Firmware Raspberry Pi' aarch64 'Famille Pi 3 / kernel8.img'
  printf '%-3s %-23s %-10s %s\n' 10 'Firmware Raspberry Pi' aarch64 'Famille Pi 4 / kernel8.img'
  printf '%-3s %-23s %-10s %s\n' 11 'Firmware Raspberry Pi' aarch64 'Famille Pi 5 / compilation seulement'
}

select_build_target() {
  local selected choice
  if command -v whiptail >/dev/null 2>&1 && [[ -n "${TERM:-}" && "${TERM:-}" != dumb ]]; then
    if ! selected="$(whiptail --title 'Mímir — Cible de compilation' --default-item native-host \
      --menu 'Cible de compilation : système natif ou machine brute | Mode / Architecture / Plateforme' 24 118 12 \
      native-host 'OS hôte       | hôte    | Compilateur local' \
      native-x86_64 'Linux natif   | x86_64  | Intel / AMD64' \
      native-aarch64 'Linux natif   | ARM64   | SDK Linux croisé si nécessaire' \
      native-riscv64 'Linux natif   | RISC-V  | SDK Linux croisé si nécessaire' \
      bios-x86_64 'Machine brute | x86_64  | BIOS PC' \
      uefi-x86_64 'Machine brute | x86_64  | UEFI PC' \
      firmware-aarch64 'Machine brute | ARM64   | QEMU virt / BSP' \
      firmware-riscv64 'Machine brute | RISC-V  | QEMU virt / BSP' \
      rpi3-aarch64 'Machine brute | ARM64   | Raspberry Pi 3 / kernel8.img' \
      rpi4-aarch64 'Machine brute | ARM64   | Raspberry Pi 4 / kernel8.img' \
      rpi5-aarch64 'Machine brute | ARM64   | Raspberry Pi 5 / compilation seule' \
      3>&1 1>&2 2>&3)"; then
      echo 'Annulé.'; exit 0
    fi
  else
    build_target_table
    while true; do
      if ! read -r -p 'Cible de compilation [1, q pour annuler]: ' choice; then echo 'Annulé.'; exit 0; fi
      case "${choice:-1}" in
        1) selected=native-host; break ;; 2) selected=native-x86_64; break ;;
        3) selected=native-aarch64; break ;; 4) selected=native-riscv64; break ;;
        5) selected=bios-x86_64; break ;; 6) selected=uefi-x86_64; break ;;
        7) selected=firmware-aarch64; break ;; 8) selected=firmware-riscv64; break ;;
        9) selected=rpi3-aarch64; break ;; 10) selected=rpi4-aarch64; break ;;
        11) selected=rpi5-aarch64; break ;; q|Q) echo 'Annulé.'; exit 0 ;;
        *) echo '[error] Choisis une ligne du tableau.' ;;
      esac
    done
  fi
  case "$selected" in
    native-host) BUILD_TARGET=native; TARGET_ARCH=host ;;
    native-x86_64|native-aarch64|native-riscv64) BUILD_TARGET=native; TARGET_ARCH="${selected#native-}" ;;
    bios-x86_64) BUILD_TARGET=bios; TARGET_ARCH=x86_64 ;;
    uefi-x86_64) BUILD_TARGET=uefi; TARGET_ARCH=x86_64 ;;
    firmware-aarch64|firmware-riscv64) BUILD_TARGET=baremetal; TARGET_ARCH="${selected#firmware-}"; TARGET_BOARD=virt ;;
    rpi3-aarch64|rpi4-aarch64|rpi5-aarch64) BUILD_TARGET=baremetal; TARGET_ARCH=aarch64; TARGET_BOARD="${selected%-aarch64}" ;;
    *) echo "[error] Cible inconnue: $selected" >&2; exit 1 ;;
  esac
}

configure_build_target() {
  local host_arch
  host_arch="$(build_host_arch)"
  if [[ "$IDE_ONLY" != 1 && "$TARGET_EXPLICIT" != 1 && -t 0 && -t 1 && "${NON_INTERACTIVE:-0}" != 1 ]]; then
    select_build_target
  fi
  BUILD_TARGET="${BUILD_TARGET:-native}"
  TARGET_ARCH="${TARGET_ARCH:-host}"
  case "$BUILD_TARGET" in native|bios|uefi|baremetal) ;; *) echo "[error] Cible inconnue: $BUILD_TARGET" >&2; exit 1 ;; esac
  case "$TARGET_ARCH" in host|x86_64|aarch64|riscv64) ;; *) echo "[error] Architecture inconnue: $TARGET_ARCH" >&2; exit 1 ;; esac
  if [[ "$BUILD_TARGET" == bios || "$BUILD_TARGET" == uefi ]]; then
    if [[ "$TARGET_ARCH" == host ]]; then TARGET_ARCH=x86_64; fi
    if [[ "$TARGET_ARCH" != x86_64 ]]; then echo '[error] BIOS/UEFI PC nécessite x86_64 ; ARM/RISC-V utilisent --target baremetal.' >&2; exit 1; fi
  elif [[ "$TARGET_ARCH" == host ]]; then TARGET_ARCH="$host_arch"; fi
  if [[ "$BUILD_TARGET" != native ]]; then
    if [[ "$IDE_ONLY" == 1 ]]; then echo '[error] --ide-only nécessite --target native.' >&2; exit 1; fi
    if [[ -z "$TARGET_BOARD" ]]; then
      if [[ "$TARGET_ARCH" == x86_64 ]]; then TARGET_BOARD=pc; else TARGET_BOARD=virt; fi
    fi
    case "$TARGET_ARCH:$TARGET_BOARD" in x86_64:pc|aarch64:virt|aarch64:rpi3|aarch64:rpi4|aarch64:rpi5|riscv64:virt) ;;
      *) echo "[error] Carte $TARGET_BOARD incompatible avec $TARGET_ARCH." >&2; exit 1 ;;
    esac
    if [[ "$BUILD_TARGET" == baremetal && "$TARGET_ARCH" == x86_64 ]]; then BUILD_TARGET=bios; fi
    if [[ "$HOST_OS" != linux ]]; then echo '[error] La construction des firmwares nécessite actuellement un hôte Linux.' >&2; exit 1; fi
    if [[ "$TARGET_ARCH" == x86_64 && "$host_arch" != x86_64 ]]; then echo '[error] Le firmware PC nécessite actuellement un compilateur hôte Linux x86_64.' >&2; exit 1; fi
    if [[ "$VIZ_BACKEND_EXPLICIT" == 1 && "${VIZ_BACKEND^^}" != NONE ]]; then
      echo '[error] Les interfaces OS (--gui) ne sont pas disponibles en bare metal ; choisir l’interface bare metal dans le questionnaire.' >&2; exit 1
    fi
    local firmware_args=(--arch "$TARGET_ARCH" --board "$TARGET_BOARD" --build-only)
    if [[ "$BUILD_TARGET" == bios || "$BUILD_TARGET" == uefi ]]; then firmware_args+=(--firmware "$BUILD_TARGET"); fi
    if [[ "$BUILD_DIR_EXPLICIT" == 1 ]]; then firmware_args+=(--build-dir "$BUILD_DIR"); fi
    if [[ -n "$TARGET_TOOLCHAIN_ROOT" ]]; then firmware_args+=(--toolchain-root "$TARGET_TOOLCHAIN_ROOT"); fi
    if [[ -n "$TARGET_SOURCES_DIR" ]]; then firmware_args+=(--sources-dir "$TARGET_SOURCES_DIR"); fi
    if [[ "$TARGET_FETCH_DEPS" == 1 ]]; then firmware_args+=(--fetch-deps); fi
    if [[ -n "$TARGET_HARDWARE_PROFILE" ]]; then
      firmware_args+=(--hardware-profile "$TARGET_HARDWARE_PROFILE")
    elif [[ -t 0 && -t 1 && "${NON_INTERACTIVE:-0}" != 1 ]]; then
      firmware_args+=(--configure-hardware)
    fi
    if [[ "${NON_INTERACTIVE:-0}" == 1 ]]; then firmware_args+=(--non-interactive); fi
    if [[ -n "$TARGET_WRITE_DEVICE" ]]; then firmware_args+=(--write-device "$TARGET_WRITE_DEVICE"); fi
    local i
    for i in "${!FEATURE_OVERRIDE_KEYS[@]}"; do
      firmware_args+=(--hardware-override "${FEATURE_OVERRIDE_KEYS[$i]}=${FEATURE_OVERRIDE_VALUES[$i]}")
    done
    printf 'Cible retenue: %s | %s | %s\n' "$BUILD_TARGET" "$TARGET_ARCH" "$TARGET_BOARD"
    exec python3 "$WORKROOT/firmware/build.py" "${firmware_args[@]}"
  fi
  if [[ -n "$TARGET_HARDWARE_PROFILE" || -n "$TARGET_WRITE_DEVICE" ]]; then
    echo '[error] --hardware-profile et --write-device sont réservés au bare metal.' >&2; exit 1
  fi
  if [[ -n "$TARGET_BOARD" ]]; then echo '[error] --board est réservé aux firmwares.' >&2; exit 1; fi
  NATIVE_CROSS=0
  if [[ "$TARGET_ARCH" != "$host_arch" ]]; then
    if [[ "$HOST_OS" != linux ]]; then echo '[error] La sélection native croisée automatique est disponible sous Linux ; utiliser un toolchain CMake adapté sur cet OS.' >&2; exit 1; fi
    NATIVE_CROSS=1
    if [[ "$BUILD_DIR_EXPLICIT" != 1 ]]; then BUILD_DIR="$WORKROOT/build-native-$TARGET_ARCH"; fi
    VIZ_BACKEND="${VIZ_BACKEND:-NONE}"
    SKIP_SYSTEM_DEPS=1
    local feature
    for feature in ENABLE_OPENMP ENABLE_VULKAN ENABLE_OPENCL MIMIR_AUTO_DETECT_GPU_BACKENDS ENABLE_CUDA ENABLE_ROCM ENABLE_MPI ENABLE_FFMPEG ENABLE_LZ4 ENABLE_SCRIPTING_JS ENABLE_SCRIPTING_RUST ENABLE_SCRIPTING_CSHARP; do
      local overridden=0 key
      for key in "${FEATURE_OVERRIDE_KEYS[@]}"; do if [[ "$key" == "$feature" ]]; then overridden=1; fi; done
      if [[ "$overridden" != 1 ]]; then set_feature_override "$feature" 0; fi
    done
  fi
  printf 'Cible retenue: native | %s | %s\n' "$TARGET_ARCH" "$HOST_OS"
}

prepare_native_cross() {
  NATIVE_TARGET_CMAKE_ARGS=()
  [[ "$NATIVE_CROSS" == 1 ]] || return 0
  local description arguments environment_line parsed_arguments
  description="$(mktemp "${TMPDIR:-/tmp}/mimir-native-config.XXXXXX")"
  local prepare_args=(--arch "$TARGET_ARCH" --build-dir "$BUILD_DIR" --output "$description")
  if [[ -n "$TARGET_TOOLCHAIN_ROOT" ]]; then prepare_args+=(--toolchain-root "$TARGET_TOOLCHAIN_ROOT"); fi
  if [[ -n "$TARGET_SOURCES_DIR" ]]; then prepare_args+=(--sources-dir "$TARGET_SOURCES_DIR"); fi
  if [[ "$TARGET_FETCH_DEPS" == 1 ]]; then prepare_args+=(--fetch-deps); fi
  if ! python3 "$WORKROOT/firmware/native.py" "${prepare_args[@]}"; then rm -f "$description"; return 1; fi
  # Read JSON as lines, never evaluate paths or compiler arguments as shell code.
  if ! parsed_arguments="$(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["cmake_args"]))' "$description")"; then
    rm -f "$description"; return 1
  fi
  while IFS= read -r arguments; do NATIVE_TARGET_CMAKE_ARGS+=("$arguments"); done <<< "$parsed_arguments"
  environment_line="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("environment",{}).get("LD_LIBRARY_PATH",""))' "$description")"
  if [[ -n "$environment_line" ]]; then export LD_LIBRARY_PATH="$environment_line"; fi
  environment_line="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("environment",{}).get("PATH",""))' "$description")"
  if [[ -n "$environment_line" ]]; then export PATH="$environment_line"; fi
  rm -f "$description"
}
