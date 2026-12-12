#!/usr/bin/env python3
"""Questionnaire matériel bare metal, sans compilation ni écriture de disque."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from hardware import default_profile, resolve_profile


class Cancelled(Exception):
    pass


class Menu:
    """Use whiptail when available, with the same questions in a text terminal."""

    def __init__(self, text=False):
        self.whiptail = None if text or os.environ.get("TERM", "dumb") == "dumb" else shutil.which("whiptail")

    def _dialog(self, *arguments):
        # Newt writes terminal control sequences to stdout as well. Keep both
        # screen streams on the TTY and collect only the answer through its
        # dedicated output descriptor.
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as answer:
            descriptor = answer.fileno()
            result = subprocess.run(
                [self.whiptail, "--title", "Mímir — Matériel bare metal", "--output-fd",
                 str(descriptor), *arguments], pass_fds=(descriptor,), check=False,
            )
            if result.returncode:
                raise Cancelled()
            answer.seek(0)
            return answer.read().strip()

    def message(self, message):
        if self.whiptail:
            self._dialog("--msgbox", message, "18", "100")
        else:
            print(message, flush=True)

    def entry(self, prompt, default=""):
        if self.whiptail:
            return self._dialog("--inputbox", prompt, "14", "100", str(default))
        try:
            answer = input(f"{prompt}\n[{default}] (q pour annuler): ").strip()
        except EOFError as error:
            raise Cancelled() from error
        if answer.lower() == "q":
            raise Cancelled()
        return answer or str(default)

    def choice(self, prompt, options, default):
        if self.whiptail:
            flattened = [item for pair in options for item in pair]
            answer = self._dialog("--default-item", default, "--menu", prompt, "22", "110",
                                  str(min(len(options), 12)), *flattened)
            if answer not in {key for key, _ in options}:
                raise ValueError(f"Réponse de menu inconnue : {answer}")
            return answer
        print(prompt)
        for index, (key, label) in enumerate(options, 1):
            print(f"  {index}. {label} ({key})")
        while True:
            answer = self.entry("Choix", default)
            if answer in {key for key, _ in options}:
                return answer
            if answer.isdigit() and 1 <= int(answer) <= len(options):
                return options[int(answer) - 1][0]
            print("Choisir une ligne du menu.")


def configure(menu, arch, board, firmware):
    profile = default_profile(arch, board, firmware)
    menu.message(
        "Décrire la machine de destination, même si elle diffère de cet ordinateur.\n"
        "Le firmware utilise ses pilotes embarqués. Les pilotes GPU Vulkan/OpenCL/CUDA/ROCm "
        "sont fournis par des bibliothèques statiques du développeur.\n"
        "UART interactive et TUI sont intégrées. Le PC propose aussi un terminal framebuffer "
        "Mímir, la GUI Arcade et un pilote Ethernet e1000 IPv4/UDP."
    )
    if arch == "x86_64":
        profile["workload"] = menu.choice("Programmes à compiler", [
            ("mimir", "Mímir : framework natif, Lua et exemple smoke"),
            ("arcade", "Exemple Arcade : jeux et interface framebuffer logicielle"),
            ("both", "Mímir et Arcade : deux images distinctes"),
        ], profile["workload"])
    else:
        menu.message("Cette carte construit Mímir et son exemple Lua. Arcade bare metal est disponible sur PC x86_64.")

    while True:
        answer = menu.entry("Mémoire RAM de la cible, en Mio", profile["ram_mib"])
        try:
            value = int(answer)
            resolve_profile({**profile, "ram_mib": value}, arch, board, firmware)
        except ValueError as error:
            menu.message(str(error))
            continue
        profile["ram_mib"] = value
        break

    profile["cpu_simd"] = menu.choice("Calcul CPU de destination", [
        ("simd", "SIMD portable : chemins vectoriels compatibles avec l'architecture cible"),
        ("scalar", "Scalaire : désactiver les optimisations SIMD du framework"),
    ], "simd" if profile["cpu_simd"] else "scalar") == "simd"

    while True:
        interface = menu.choice("Interface de communication avec la machine", [
            ("serial", "Console série UART : CLI Mímir et diagnostics"),
            ("gui", "GUI PC : terminal framebuffer Mímir ou interface Arcade"),
            ("tui", "TUI : menu de démarrage, éditeur de commande et console Lua via UART"),
        ], "gui" if profile["workload"] in ("arcade", "both") else "serial")
        try:
            resolve_profile({**profile, "interface": interface}, arch, board, firmware)
        except ValueError as error:
            menu.message(str(error))
            continue
        profile["interface"] = interface
        break

    while True:
        storage = menu.choice("Contrôleur de stockage de destination", [
            ("auto", "Pilote de la carte : ATA PC, virtio virt, SD Pi 3/4"),
            ("none", "RAM uniquement : aucune sauvegarde persistante"),
            ("ata", "ATA IDE : PC (SATA nécessite le mode compatible IDE)"),
            ("virtio", "Virtio MMIO : cartes QEMU ARM64 / RISC-V virt"),
            ("sd", "SD SDHCI : Raspberry Pi 3 / 4"),
            ("nvme", "NVMe : pilote natif non implémenté"),
            ("usb", "USB stockage : pilote natif non implémenté"),
        ], profile["storage"])
        try:
            resolve_profile({**profile, "storage": storage}, arch, board, firmware)
        except ValueError as error:
            menu.message(str(error))
            continue
        profile["storage"] = storage
        break

    if arch == "x86_64":
        while True:
            input_mode = menu.choice("Périphériques d'entrée présents", [
                ("auto", "Sondes du runtime : PS/2 et protocoles UEFI si disponibles"),
                ("none", "Aucun clavier / aucune souris locale requis"),
                ("ps2", "Clavier / souris PS/2"),
                ("uefi", "USB HID exposé par les protocoles UEFI (démarrage UEFI)"),
            ], profile["input"])
            try:
                resolve_profile({**profile, "input": input_mode}, arch, board, firmware)
            except ValueError as error:
                menu.message(str(error))
                continue
            profile["input"] = input_mode
            break

    profile["gpu"] = menu.choice("Matériel graphique présent sur la cible", [
        ("none", "Aucun GPU à déclarer / inconnu"), ("intel", "GPU Intel"),
        ("amd", "GPU AMD"), ("nvidia", "GPU NVIDIA"), ("other", "Autre GPU"),
    ], profile["gpu"])
    if profile["gpu"] != "none":
        while True:
            api = menu.choice("Pilote GPU statique fourni par le développeur", [
                ("cpu", "Terminer la sélection des pilotes GPU"),
                ("vulkan", "Vulkan : fournir les archives du runtime Mímir bare metal"),
                ("opencl", "OpenCL : fournir les archives du runtime Mímir bare metal"),
                ("cuda", "CUDA : fournir les archives du runtime Mímir bare metal"),
                ("rocm", "ROCm : fournir les archives du runtime Mímir bare metal"),
            ], "cpu")
            if api == "cpu":
                break
            paths = menu.entry("Archives .a absolues pour " + api.upper() +
                ". Séparer plusieurs archives par ; . Vide = ignorer.\n"
                "L'archive doit exporter mimir_baremetal_" + api + "_runtime_v1 "
                "(contrat src/runtimes/baremetal/StaticDrivers.hpp).", "")
            if not paths:
                continue
            request = {**profile, "gpu_apis": list(dict.fromkeys([*profile["gpu_apis"], api])),
                       "gpu_libraries": {**profile["gpu_libraries"], api: [p.strip() for p in paths.split(';') if p.strip()]}}
            try:
                resolve_profile(request, arch, board, firmware)
            except ValueError as error:
                menu.message(str(error))
                continue
            profile = request

    profile["network"] = menu.choice("Matériel réseau présent (inventaire de la cible)", [
        ("none", "Aucune interface réseau"),
        ("ethernet", "Ethernet présent : pilote e1000 intégré ou archives du développeur"),
        ("wifi", "Wi-Fi présent : pilote du développeur nécessaire"),
        ("ethernet+wifi", "Ethernet et Wi-Fi présents : choisir un pilote ci-dessous"),
    ], profile["network"])
    if profile["network"] != "none":
        if arch in ("x86_64", "aarch64", "riscv64"):
            network_options = [("none", "Inventaire uniquement : aucun accès distant")]
            if arch == "x86_64" and profile["network"] != "wifi":
                network_options.append(("e1000", "Intel 82540EM e1000 PCI (8086:100e) : IPv4, ICMP et console UDP/7777"))
            network_options.append(("static", "Bibliothèques réseau statiques du développeur (ABI net.hpp)"))
            profile["network_driver"] = menu.choice("Activer un pilote réseau sur la cible", network_options, "none")
            if profile["network_driver"] == "static":
                while True:
                    paths = menu.entry("Archives .a réseau (chemins absolus séparés par ;) ; ABI firmware/runtime/net.hpp", "")
                    if not paths:
                        profile["network_driver"] = "none"
                        break
                    candidate = {**profile, "network_libraries": [p.strip() for p in paths.split(';') if p.strip()]}
                    try:
                        resolve_profile(candidate, arch, board, firmware)
                    except ValueError as error:
                        menu.message(str(error))
                        continue
                    profile = candidate
                    break
            if profile["network_driver"] != "none":
                menu.message("La console UDP permet d'envoyer des commandes au programme, sans authentification. "
                             "Utiliser uniquement un réseau isolé et de confiance. Le pilote e1000 intégré n’offre pas TCP, DHCP, Wi-Fi ou SSH.")
                while True:
                    ip = menu.entry("Adresse IPv4 statique de destination", profile["network_ip"])
                    try:
                        resolve_profile({**profile, "network_ip": ip}, arch, board, firmware)
                    except ValueError as error:
                        menu.message(str(error))
                        continue
                    profile["network_ip"] = ip
                    break
        else:
            menu.message("La pile Ethernet intégrée est disponible sur PC e1000. Aucun pilote Wi-Fi n'est inclus.")

    while True:
        profile["deployment_device"] = menu.entry(
            "OPTIONNEL — Périphérique externe à préparer après compilation (ex. /dev/sdb).\n"
            "Laisser vide désactive cette étape. Aucune écriture pendant ce questionnaire.\n"
            "Une validation du périphérique et une confirmation seront exigées après génération de l'image.", "",
        )
        try:
            resolved = resolve_profile(profile, arch, board, firmware)
        except ValueError as error:
            menu.message(str(error))
            continue
        break
    warnings = resolved.get("warnings", [])
    summary = (
        f"Cible : {arch} / {board} / {firmware}\n"
        f"Programmes : {profile['workload']} ; RAM : {profile['ram_mib']} Mio\n"
        f"Interface : {profile['interface']} ; stockage : {profile['storage']}\n"
        f"GPU : {profile['gpu']} ; pilotes statiques : {profile['gpu_apis']} ; réseau : {profile['network_driver']}\n"
        f"Périphérique externe : {profile['deployment_device'] or 'désactivé'}"
    )
    if warnings:
        summary += "\n\n" + "\n".join(warnings)
    menu.message(summary)
    return resolved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("x86_64", "aarch64", "riscv64"), required=True)
    parser.add_argument("--board", choices=("pc", "virt", "rpi3", "rpi4", "rpi5"), required=True)
    parser.add_argument("--firmware", choices=("bios", "uefi"), default="bios")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", action="store_true", help="Utiliser les questions texte plutôt que whiptail")
    args = parser.parse_args(argv)
    try:
        result = configure(Menu(args.text), args.arch, args.board, args.firmware)
    except (Cancelled, KeyboardInterrupt):
        print("Configuration annulée ; aucune écriture de périphérique.", file=sys.stderr)
        return 130
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Profil matériel enregistré : {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
