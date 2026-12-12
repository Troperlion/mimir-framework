"""Read-only Linux CPU topology used by the launcher; no model/runtime imports."""
from pathlib import Path
import json
import os
import sys


def integer(path, fallback):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return fallback


def discover(allowed=None, root=Path('/sys/devices/system/cpu')):
    if allowed is None:
        try:
            allowed = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            allowed = range(os.cpu_count() or 1)
    allowed = sorted(set(int(n) for n in allowed if int(n) >= 0))
    cores = {}
    topology_known = True
    caches = {}
    records = []
    for cpu in allowed:
        base = root / ('cpu' + str(cpu))
        actual_core = integer(base / 'topology/core_id', -1)
        topology_known = topology_known and actual_core >= 0
        key = (integer(base / 'topology/physical_package_id', 0),
               integer(base / 'topology/die_id', 0),
               actual_core if actual_core >= 0 else cpu)
        cores.setdefault(key, []).append(cpu)
        last, shared = 0, ''
        for index in range(16):
            cache = base / 'cache' / ('index' + str(index))
            level = integer(cache / 'level', 0)
            try:
                if level > last and (cache / 'type').read_text().strip() in ('Unified', 'Data'):
                    value = (cache / 'shared_cpu_list').read_text().strip()
                    if value:
                        last, shared = level, value
            except OSError:
                pass
        if shared:
            caches.setdefault((key[0], shared), set()).add(key)
        records.append({'cpu': cpu, 'package': key[0], 'die': key[1], 'core': key[2], 'llc': shared})
    ordered = []
    for lane in range(max((len(v) for v in cores.values()), default=0)):
        for key in sorted(cores):
            if lane < len(cores[key]):
                ordered.append(cores[key][lane])
    return {'logical': len(allowed), 'physical': len(cores) if topology_known else 0, 'ordered': ordered,
            'places': ','.join('{' + str(cpu) + '}' for cpu in ordered),
            'cache_core_counts': sorted({len(c) for c in caches.values()}) if topology_known else [], 'cpus': records}


if __name__ == '__main__':
    result = discover()
    if len(sys.argv) > 1 and sys.argv[1] == '--shell':
        # Only integers and an integer-derived OpenMP places expression leave
        # this helper. The launcher reads fields; it never evals Python output.
        print(str(result['logical']) + '\t' + str(result['physical']) + '\t' + result['places'])
    else:
        print(json.dumps(result, sort_keys=True))
