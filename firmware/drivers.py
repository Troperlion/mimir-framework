"""Validate developer-supplied static runtime providers before starting a build."""
import hashlib
from pathlib import Path
import subprocess

MACHINES = {'x86_64': 'Advanced Micro Devices X86-64', 'aarch64': 'AArch64', 'riscv64': 'RISC-V'}


def validate_archives(api, archives, architecture, required_symbols=None):
    if not isinstance(archives, list) or not archives or any(not isinstance(p, str) for p in archives):
        raise ValueError(f'gpu_libraries.{api} doit contenir au moins une archive statique .a')
    result = []
    symbols = ''
    for value in archives:
        path = Path(value)
        if not path.is_absolute() or path.suffix != '.a' or not path.is_file():
            raise ValueError(f'Archive statique absolue introuvable : {value}')
        if any(c in value for c in (';', '\n', '\r')):
            raise ValueError('Le chemin d’une archive ne peut pas contenir un séparateur CMake')
        with path.open('rb') as stream:
            if stream.read(8) != b'!<arch>\n':
                raise ValueError(f'Archive .a standard requise (pas une archive thin) : {path}')
        try:
            listing = subprocess.run(['readelf', '-h', str(path)], capture_output=True, text=True, check=True).stdout
            found = [line.split(':', 1)[1].strip() for line in listing.splitlines() if 'Machine:' in line]
            if not found or any(machine != MACHINES[architecture] for machine in found):
                raise ValueError(f'Architecture incompatible dans {path} : {found} ; attendu {architecture}')
            symbols += subprocess.run(['nm', '-g', '--defined-only', str(path)], capture_output=True,
                                      text=True, check=True).stdout
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f'Impossible de vérifier l’archive {path} : {error}') from error
        result.append({'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    required = required_symbols or [f'mimir_baremetal_{api}_runtime_v1']
    exported = {line.split()[-1] for line in symbols.splitlines()
                if len(line.split()) >= 3 and line.split()[-2] == 'T'}
    for symbol in required:
        if symbol not in exported:
            raise ValueError(f'Les archives {api} doivent exporter le symbole fort {symbol}')
    return result
