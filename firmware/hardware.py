"""Validated target hardware choices shared by the configurator and builders.

These are capabilities of the checked-in bare-metal runtimes, not capabilities
inferred from the build host. A GPU's presence alone cannot provide its driver.
Only options with an implemented runtime path produce build switches here.
"""
import json
import ipaddress

from drivers import validate_archives
from pathlib import Path

GPU_APIS = ("vulkan", "opencl", "cuda", "rocm")
WORKLOADS = ("mimir", "arcade", "both")
_BOARDS = {"x86_64": ("pc",), "aarch64": ("virt", "rpi3", "rpi4", "rpi5"), "riscv64": ("virt",)}
_DERIVED = {"cmake_args", "runtime_defines", "capabilities", "warnings", "driver_archives", "runtime_libraries"}


def default_profile(arch, board, firmware="bios"):
    """Return portable defaults for an explicitly selected destination."""
    if arch not in _BOARDS or board not in _BOARDS[arch]:
        raise ValueError(f"Carte incompatible avec l'architecture : {arch}/{board}")
    if firmware not in ("bios", "uefi"):
        raise ValueError("Le protocole PC doit être bios ou uefi")
    return {
        "schema": 1, "architecture": arch, "board": board, "firmware": firmware,
        "ram_mib": 512 if board.startswith("rpi") else 2048,
        "cpu_simd": True, "interface": "serial", "storage": "auto", "input": "auto",
        "gpu": "none", "gpu_apis": [], "network": "none", "workload": "mimir",
        "deployment_device": "", "gpu_libraries": {}, "network_driver": "none", "network_libraries": [], "network_ip": "10.0.2.15",
    }


def _choice(profile, key, choices):
    value = profile[key]
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{key} doit être parmi : {', '.join(choices)}")
    return value


def resolve_profile(raw, arch, board, firmware="bios"):
    """Validate requested hardware and derive the actual build capabilities.

    Generated keys are discarded and recomputed when loading a saved resolved
    profile, so an edited report cannot inject arbitrary compiler arguments.
    Unsupported explicit driver/API requests fail before compilation starts.
    """
    profile = default_profile(arch, board, firmware)
    if not isinstance(raw, dict):
        raise ValueError("Le profil matériel doit être un objet JSON")
    unknown = set(raw) - set(profile) - _DERIVED
    if unknown:
        raise ValueError("Champs matériels inconnus : " + ", ".join(sorted(unknown)))
    profile.update({key: value for key, value in raw.items() if key not in _DERIVED})
    if type(profile["schema"]) is not int or profile["schema"] != 1:
        raise ValueError("Version de profil matériel non prise en charge (schema=1 requis)")
    for key, expected in (("architecture", arch), ("board", board), ("firmware", firmware)):
        if profile[key] != expected:
            raise ValueError(f"Le profil {key}={profile[key]} ne correspond pas à la cible {expected}")
    minimum_ram = 512 if board.startswith("rpi") else 2048
    if type(profile["ram_mib"]) is not int or not minimum_ram <= profile["ram_mib"] <= 1048576:
        raise ValueError(f"ram_mib doit être un entier entre {minimum_ram} et 1048576 Mio")
    if type(profile["cpu_simd"]) is not bool:
        raise ValueError("cpu_simd doit être un booléen JSON")
    interface = _choice(profile, "interface", ("serial", "gui", "tui"))
    storage = _choice(profile, "storage", ("auto", "none", "ata", "virtio", "sd", "nvme", "usb"))
    input_device = _choice(profile, "input", ("auto", "none", "ps2", "uefi"))
    gpu = _choice(profile, "gpu", ("none", "intel", "amd", "nvidia", "other"))
    network = _choice(profile, "network", ("none", "ethernet", "wifi", "ethernet+wifi"))
    workload = _choice(profile, "workload", WORKLOADS)
    if not isinstance(profile["gpu_apis"], list) or any(
        not isinstance(api, str) or api not in GPU_APIS for api in profile["gpu_apis"]
    ):
        raise ValueError("gpu_apis doit être une liste parmi : " + ", ".join(GPU_APIS))
    libraries = profile["gpu_libraries"]
    if not isinstance(libraries, dict) or set(libraries) - set(GPU_APIS):
        raise ValueError("gpu_libraries doit associer vulkan/opencl/cuda/rocm à des listes d'archives .a")
    if set(libraries) != set(profile["gpu_apis"]):
        raise ValueError("Chaque API GPU demandée doit avoir ses bibliothèques statiques dans gpu_libraries")
    driver_archives = {api: validate_archives(api, paths, arch) for api, paths in libraries.items()}
    network_driver = _choice(profile, "network_driver", ("none", "e1000", "static"))
    if network_driver == "e1000" and arch != "x86_64":
        raise ValueError("Le pilote e1000 PCI est actuellement disponible sur PC x86_64")
    network_archives = []
    if network_driver == "static":
        network_archives = validate_archives("network", profile["network_libraries"], arch,
            ["bm_net_init", "bm_net_ready", "bm_net_poll", "bm_net_read", "bm_net_write"])
    elif profile["network_libraries"] != []:
        raise ValueError("network_libraries nécessite network_driver=static")
    try:
        if not isinstance(profile["network_ip"], str):raise TypeError("string required")
        ip = ipaddress.IPv4Address(profile["network_ip"])
    except (ipaddress.AddressValueError, TypeError) as error:
        raise ValueError("network_ip doit être une adresse IPv4 statique") from error
    if ip.is_multicast or ip.is_unspecified or ip.is_loopback or int(ip) == 0xffffffff:
        raise ValueError("network_ip doit être une adresse unicast de la machine cible")
    destination = profile["deployment_device"]
    if not isinstance(destination, str) or any(ord(char) < 32 or ord(char) == 127 for char in destination):
        raise ValueError("deployment_device doit être un chemin texte sans caractères de contrôle")
    if destination and not Path(destination).is_absolute():
        raise ValueError("deployment_device doit être un chemin absolu")
    if arch != "x86_64" and workload != "mimir":
        raise ValueError("L'exemple Arcade bare metal nécessite la cible PC x86_64")
    if interface == "gui" and arch != "x86_64":
        raise ValueError("La GUI framebuffer nécessite actuellement un PC x86_64")
    native_storage = (
        "ata" if arch == "x86_64" else "virtio" if board == "virt" else
        "sd" if board in ("rpi3", "rpi4") else "none"
    )
    if storage not in ("auto", "none", native_storage):
        raise ValueError(f"Stockage {storage} non pris en charge par {arch}/{board} ; pilote disponible : {native_storage}")
    effective_storage = native_storage if storage == "auto" else storage
    if input_device == "ps2" and arch != "x86_64":
        raise ValueError("Le pilote PS/2 bare metal nécessite un PC x86_64")
    if input_device == "uefi" and (arch != "x86_64" or firmware != "uefi"):
        raise ValueError("Les entrées USB/HID via UEFI nécessitent la cible PC UEFI")
    warnings = []
    if gpu != "none":
        warnings.append(f"GPU {gpu} déclaré : pilotes statiques demandés {profile['gpu_apis']} ; disponibilité réelle vérifiée à l’initialisation, sans activation des SDK de l’hôte.")
    if network != "none":
        warnings.append("Réseau activé : IPv4 statique, ARP, ICMP et console UDP/7777 sans authentification ; réseau isolé uniquement." if network_driver != "none" else f"Matériel réseau {network} déclaré sans pilote actif ; aucun accès distant activé.")
    if board == "rpi5":
        warnings.append("Pi 5 : compilation seulement, aucun pilote de stockage persistant ni validation physique.")
    if effective_storage == "none":
        warnings.append("Stockage persistant désactivé : les fichiers de travail et checkpoints restent en RAM.")
    profile["cmake_args"] = [
        "-DENABLE_SIMD=" + ("ON" if profile["cpu_simd"] else "OFF"),
        "-DMIMIR_PORTABLE_BUILD=ON",
        *["-DENABLE_" + api.upper() + "=OFF" for api in GPU_APIS],
        "-DMIMIR_AUTO_DETECT_GPU_BACKENDS=OFF",
    ]
    for api in GPU_APIS:
        paths = ";".join(item["path"] for item in driver_archives.get(api, []))
        profile["cmake_args"].append("-DMIMIR_BAREMETAL_DRIVER_" + api.upper() + "_LIBRARIES=" + paths)
    profile["driver_archives"] = {**driver_archives, **({"network": network_archives} if network_archives else {})}
    profile["runtime_libraries"] = [item["path"] for item in network_archives]
    profile["runtime_defines"] = [
        "BM_ENABLE_DISK=" + str(int(effective_storage != "none")),
        "BM_ENABLE_CONSOLE=1",
        "BM_ENABLE_TUI=" + str(int(interface == "tui" or interface == "gui" and workload != "arcade")),
        "BM_ENABLE_FRAMEBUFFER_CONSOLE=" + str(int(interface == "gui" and workload != "arcade")),
        "BM_ENABLE_NETWORK=" + str(int(network_driver != "none")),
        "BM_NET_IPV4=" + hex(int(ip)),
    ]
    profile["runtime_defines"] += ["BM_DRIVER_"+api.upper()+"="+str(int(api in libraries)) for api in GPU_APIS]
    if arch == "x86_64":
        profile["runtime_defines"] += [
            "BM_ENABLE_PCI_INVENTORY=1",
            "BM_INPUT_PS2=" + str(int(input_device in ("auto", "ps2"))),
            "BM_INPUT_UEFI=" + str(int(input_device in ("auto", "uefi"))),
        ]
    profile["capabilities"] = {
        "storage": effective_storage, "persistent_storage": effective_storage != "none",
        "serial_output": True, "interactive_serial_input": True,
        "gui": arch == "x86_64" and interface == "gui",
        "gui_renderer": "software_framebuffer" if interface == "gui" else None,
        "tui": interface == "tui", "network": network_driver != "none", "network_protocols": ["arp", "ipv4", "icmp", "udp_console"] if network_driver == "e1000" else ["developer_static"] if network_driver == "static" else [], "gpu_apis": list(profile["gpu_apis"]),
        "input_drivers": ([name for name, enabled in (("ps2", input_device in ("auto", "ps2")), ("uefi_usb_hid", firmware == "uefi" and input_device in ("auto", "uefi"))) if enabled]) if arch == "x86_64" else [],
        "execution_threads": 1, "minimum_ram_mib": minimum_ram,
    }
    profile["warnings"] = warnings
    return profile


def load_profile(path, arch, board, firmware="bios"):
    """Load a JSON profile without executing any of its content."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Profil matériel illisible : {path}: {error}") from error
    return resolve_profile(raw, arch, board, firmware)
