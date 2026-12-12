#!/usr/bin/env python3
"""Reversible, resumable document-level OCR filtering for an indexed text corpus.

Plan first, then --apply. Rejected bytes are retained verbatim, so cleaning does
not require enough disk space for a second full copy of the corpus. --restore
reconstructs original shards and restores every changed manifest/index.
"""
import argparse
import bisect
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

OCR_SOURCE = 'PleIAs/French-PD-Books'
CHUNK = 4 * 1024 * 1024


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def rooted(root, name):
    path = root / name
    if Path(name).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path outside corpus: {name}')
    return path


def rejected(doc, minimum, reject_invalid=False):
    if doc.get('source') != OCR_SOURCE:
        return False
    score = doc.get('original_metadata', {}).get('ocr')
    try:
        score = float(score)
    except (ValueError, TypeError):
        return reject_invalid
    if not math.isfinite(score) or not 0 <= score <= 100:
        return reject_invalid
    return score < minimum


def plan_cleanup(root, output, minimum, reject_invalid=False):
    index = json.loads((root / 'dataset.index.json').read_text())
    expected = {}
    for profile in index['profiles'].values():
        for entries in profile['splits'].values():
            for entry in entries:
                previous = expected.setdefault(entry['path'], entry)
                if previous.get('sha256') != entry.get('sha256'):
                    raise ValueError('Inconsistent index entries: ' + entry['path'])
    removed = []
    source_counts = collections.Counter()
    source_bytes = collections.Counter()
    split_counts = collections.Counter()
    split_bytes = collections.Counter()
    starter_used = collections.Counter()
    starter_offset = 0
    starter_ranges = []
    unknown = 0
    total = 0
    with (root / 'metadata/documents.jsonl').open('rb') as stream:
        for line in stream:
            # All original documents are needed to reproduce the starter's order.
            doc = json.loads(line)
            total += 1
            remove = rejected(doc, minimum, reject_invalid)
            source = doc['source']
            if source == OCR_SOURCE:
                try:
                    score = float(doc.get('original_metadata', {}).get('ocr'))
                    if not math.isfinite(score) or not 0 <= score <= 100:
                        unknown += 1
                except (ValueError, TypeError):
                    unknown += 1
            if doc['file'].startswith('train/') and starter_used[source] + doc['bytes'] <= 16_000_000:
                starter_used[source] += doc['bytes']
                if remove:
                    starter_ranges.append(dict(offset=starter_offset, bytes=doc['bytes'], sha256=doc['sha256']))
                starter_offset += doc['bytes']
            if remove:
                removed.append({key: doc.get(key) for key in
                    ('file', 'offset', 'bytes', 'sha256', 'source', 'id', 'title', 'original_metadata')})
                source_counts[source] += 1
                source_bytes[source] += doc['bytes']
                split = doc['file'].split('/')[0]
                split_counts[split] += 1
                split_bytes[split] += doc['bytes']
    by_file = collections.defaultdict(list)
    for doc in removed:
        by_file[doc['file']].append({key: doc[key] for key in ('offset', 'bytes', 'sha256')})
    hashes = {doc['sha256'] for doc in removed}
    evaluation = root / 'evaluation/documents.jsonl'
    if evaluation.exists():
        with evaluation.open() as stream:
            for line in stream:
                doc = json.loads(line)
                if doc['sha256'] in hashes:
                    by_file[doc['file']].append({key: doc[key] for key in ('offset', 'bytes', 'sha256')})
    if starter_ranges:
        if (root / 'demarrage-32Mo.txt').stat().st_size != starter_offset:
            raise ValueError('Starter provenance cannot be reproduced; refusing partial cleanup')
        by_file['demarrage-32Mo.txt'] = starter_ranges
    files = {}
    for name, ranges in sorted(by_file.items()):
        path = rooted(root, name)
        ranges.sort(key=lambda item: item['offset'])
        end = 0
        for item in ranges:
            if item['offset'] < end or item['bytes'] < 2:
                raise ValueError('Overlapping/invalid document ranges: ' + name)
            end = item['offset'] + item['bytes']
        if end > path.stat().st_size:
            raise ValueError('Document range exceeds source: ' + name)
        entry = expected.get(name)
        if not entry or path.stat().st_size != entry['bytes']:
            raise ValueError('Missing or inconsistent indexed source: ' + name)
        files[name] = dict(bytes=entry['bytes'], sha256=entry['sha256'], ranges=ranges)
    metadata = [name for name in ('metadata/documents.jsonl', 'evaluation/documents.jsonl',
                'evaluation/heldout-catalog.jsonl') if (root / name).exists()]
    # Optional metadata referenced by the evaluation manifest is also preserved;
    # unrelated supplements and dialogue data are not edited.
    result = dict(version=1, root=str(root.resolve()), min_ocr=minimum, reject_invalid_ocr=reject_invalid,
        index_sha256=digest(root / 'dataset.index.json'), files=files,
        metadata=metadata, rejected_documents=removed, scanned_documents=total,
        unknown_ocr_documents=unknown, removed_documents=len(removed),
        removed_bytes=sum(source_bytes.values()), removed_by_source=dict(source_counts),
        removed_bytes_by_source=dict(source_bytes), removed_by_split=dict(split_counts),
        removed_bytes_by_split=dict(split_bytes), created_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    atomic_json(output, result)
    print(json.dumps({key: value for key, value in result.items()
        if key not in ('files', 'rejected_documents')}, ensure_ascii=False), flush=True)
    return result


def copy_bytes(source, target, count, *hashers):
    while count:
        data = source.read(min(CHUNK, count))
        if not data:
            raise ValueError('Unexpected end of source')
        target.write(data)
        for hasher in hashers:
            hasher.update(data)
        count -= len(data)


def finish_file(stream):
    stream.flush()
    os.fsync(stream.fileno())


def prepare_file(root, run, name, spec):
    source = rooted(root, name)
    staged = run / 'staged' / name
    quarantine = run / 'removed' / name
    staged.parent.mkdir(parents=True, exist_ok=True)
    quarantine.parent.mkdir(parents=True, exist_ok=True)
    original_hash, clean_hash, removed_hash = (hashlib.sha256() for _ in range(3))
    offset = 0
    with source.open('rb') as inp, staged.open('wb') as clean, quarantine.open('wb') as bad:
        for item in spec['ranges']:
            copy_bytes(inp, clean, item['offset'] - offset, original_hash, clean_hash)
            document_hash = hashlib.sha256()
            copy_bytes(inp, bad, item['bytes'] - 2, original_hash, removed_hash, document_hash)
            ending = inp.read(2)
            if ending != b'\n\n' or document_hash.hexdigest() != item['sha256']:
                raise ValueError('Document boundary/hash mismatch: ' + name + ':' + str(item['offset']))
            bad.write(ending)
            original_hash.update(ending)
            removed_hash.update(ending)
            offset = item['offset'] + item['bytes']
        copy_bytes(inp, clean, spec['bytes'] - offset, original_hash, clean_hash)
        if inp.read(1) or original_hash.hexdigest() != spec['sha256']:
            raise ValueError('Source changed or checksum mismatch: ' + name)
        finish_file(clean)
        finish_file(bad)
    os.chmod(staged, source.stat().st_mode & 0o777)
    return dict(phase='ready', bytes=staged.stat().st_size, sha256=clean_hash.hexdigest(),
        removed_bytes=quarantine.stat().st_size, removed_sha256=removed_hash.hexdigest())


def shifted_offset(spec, old_offset):
    if '_starts' not in spec:
        spec['_starts'] = [item['offset'] for item in spec['ranges']]
        spec['_prefix'] = [0]
        for item in spec['ranges']:
            spec['_prefix'].append(spec['_prefix'][-1] + item['bytes'])
    count = bisect.bisect_left(spec['_starts'], old_offset)
    if count and old_offset < spec['ranges'][count - 1]['offset'] + spec['ranges'][count - 1]['bytes']:
        raise ValueError('Metadata starts inside an excluded document')
    return old_offset - spec['_prefix'][count]


def rewrite_metadata(root, run, name, plan, hashes):
    original = run / 'backup' / name
    target = rooted(root, name)
    temp = target.with_name(target.name + '.ocr-clean.tmp')
    with original.open('rb') as inp, temp.open('wb') as out:
        for line in inp:
            doc = json.loads(line)
            if doc.get('sha256') in hashes:
                continue
            changed = False
            if doc.get('file') in plan['files']:
                doc['offset'] = shifted_offset(plan['files'][doc['file']], doc['offset'])
                changed = True
            origin = doc.get('original')
            if isinstance(origin, dict) and origin.get('file') in plan['files']:
                origin['offset'] = shifted_offset(plan['files'][origin['file']], origin['offset'])
                changed = True
            out.write((json.dumps(doc, ensure_ascii=False) + '\n').encode() if changed else line)
        finish_file(out)
    os.replace(temp, target)


def backup_file(root, run, name):
    source = rooted(root, name)
    target = run / 'backup' / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + '.tmp')
        shutil.copy2(source, temp)
        with temp.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temp, target)


def apply_cleanup(plan_path, run):
    plan = json.loads(plan_path.read_text())
    root = Path(plan['root'])
    if not run.is_relative_to(root) or run == root:
        raise ValueError('Quarantine must be a subdirectory of the corpus')
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / 'state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state['plan_sha256'] != digest(plan_path):
            raise ValueError('This run belongs to a different cleanup plan')
        if state['phase'] == 'complete':
            print('Cleanup already complete:', run)
            return
        if state['phase'].startswith('restor'):
            raise ValueError('Cannot apply a restored/restoring cleanup')
    else:
        if digest(root / 'dataset.index.json') != plan['index_sha256']:
            raise ValueError('Dataset index changed since planning')
        state = dict(phase='backing_up', plan_sha256=digest(plan_path), files={})
        shutil.copy2(plan_path, run / 'plan.json')
        atomic_json(state_path, state)
    if state['phase'] == 'backing_up':
        backups = ['dataset.index.json'] + plan['metadata']
        backups += [name for name in ('SHA256SUMS', 'evaluation/SHA256SUMS', 'status.json', 'README.md', 'metadata/dedup.sqlite') if (root / name).exists()]
        for name in backups:
            backup_file(root, run, name)
        state['backups'] = backups
        state['phase'] = 'filtering'
        atomic_json(state_path, state)
    for i, (name, spec) in enumerate(plan['files'].items(), 1):
        status = state['files'].get(name)
        source = rooted(root, name)
        pending = run / 'pending' / name
        staged = run / 'staged' / name
        if status and status['phase'] == 'applied':
            if pending.exists():
                pending.unlink()
            continue
        if not status:
            print(f'[{i}/{len(plan["files"])}] Filter {name}', flush=True)
            status = prepare_file(root, run, name, spec)
            state['files'][name] = status
            atomic_json(state_path, state)
        if status['phase'] == 'ready':
            pending.parent.mkdir(parents=True, exist_ok=True)
            # Recover either side of the two atomic renames after interruption.
            if staged.exists():
                if not pending.exists():
                    os.replace(source, pending)
                os.replace(staged, source)
            if source.stat().st_size != status['bytes'] or digest(source) != status['sha256']:
                raise ValueError('Filtered source verification failed: ' + name)
            status['phase'] = 'applied'
            atomic_json(state_path, state)
            if pending.exists():
                pending.unlink()
    state['phase'] = 'manifests'
    atomic_json(state_path, state)
    hashes = {doc['sha256'] for doc in plan['rejected_documents']}
    for name in plan['metadata']:
        print('Rewrite provenance', name, flush=True)
        rewrite_metadata(root, run, name, plan, hashes)
    original_index = json.loads((run / 'backup/dataset.index.json').read_text())
    for profile in original_index['profiles'].values():
        for entries in profile['splits'].values():
            for entry in entries:
                result = state['files'].get(entry['path'])
                if result:
                    entry.update(bytes=result['bytes'], sha256=result['sha256'])
    previous_cleanup = original_index.get('ocr_cleanup')
    original_index['ocr_cleanup'] = dict(min_score=plan['min_ocr'], source=OCR_SOURCE,
        removed_documents=plan['removed_documents'], removed_bytes=plan['removed_bytes'],
        quarantine=str(run.relative_to(root)), report=str((run / 'report.json').relative_to(root)))
    if previous_cleanup:
        original_index['ocr_cleanup']['previous_cleanup'] = previous_cleanup
    original_index['ocr_cleanup']['cumulative_removed_documents'] = plan['removed_documents'] + (
        previous_cleanup.get('cumulative_removed_documents', previous_cleanup['removed_documents']) if previous_cleanup else 0)
    original_index['ocr_cleanup']['cumulative_removed_bytes'] = plan['removed_bytes'] + (
        previous_cleanup.get('cumulative_removed_bytes', previous_cleanup['removed_bytes']) if previous_cleanup else 0)
    # Update the build inventory without altering the original historical logs.
    if 'status.json' in state['backups']:
        stats = json.loads((run / 'backup/status.json').read_text())
        stats['documents'] -= plan['removed_documents']
        stats['bytes'] -= plan['removed_bytes']
        for source, count in plan['removed_by_source'].items():
            stats['sources'][source]['documents'] -= count
            stats['sources'][source]['bytes'] -= plan['removed_bytes_by_source'][source]
        for split, count in plan['removed_by_split'].items():
            stats['splits'][split]['documents'] -= count
            stats['splits'][split]['bytes'] -= plan['removed_bytes_by_split'][split]
        if 'demarrage-32Mo.txt' in state['files']:
            stats['demarrage_bytes'] = state['files']['demarrage-32Mo.txt']['bytes']
        stats['ocr_cleanup'] = original_index['ocr_cleanup']
        atomic_json(root / 'status.json', stats)
    if 'metadata/dedup.sqlite' in state['backups']:
        import sqlite3
        with sqlite3.connect(root / 'metadata/dedup.sqlite') as db:
            db.executemany('DELETE FROM hashes WHERE hash=?', ((bytes.fromhex(h),) for h in hashes))
    for sums_name in ('SHA256SUMS', 'evaluation/SHA256SUMS'):
        if sums_name not in state['backups']:
            continue
        lines = []
        for line in (run / 'backup' / sums_name).read_text().splitlines():
            checksum, name = line.split(None, 1)
            name = name.lstrip('* ')
            relative = str(Path(sums_name).parent / name)
            if relative in state['files']:
                checksum = state['files'][relative]['sha256']
            lines.append(checksum + '  ' + name)
        (root / sums_name).write_text('\n'.join(lines) + '\n')
    if 'README.md' in state['backups']:
        original = (run / 'backup/README.md').read_text()
        unknown_policy = ('Les scores absents ou hors plage sont mis en quarantaine. ' if plan.get('reject_invalid_ocr') else 'Les scores inconnus ne sont pas assimilés à des erreurs. ')
        (root / 'README.md').write_text(original +
            '\n\n## Filtrage OCR appliqué\n\n'
            f"Score OCR conservé : au moins {plan['min_ocr']:g}/100 pour {OCR_SOURCE}. "
            f"{plan['removed_documents']} documents écartés ; texte brut en quarantaine "
            f"dans `{run.relative_to(root)}`. " + unknown_policy +
            'Wikipédia, les dialogues et les compléments sont conservés. '
            'Les anciens rapports de construction restent historiques ; le rapport du '
            'nettoyage et son état se trouvent dans la quarantaine.\n')
    # Commit the index last: loaders reject inconsistent checksums during maintenance.
    atomic_json(root / 'dataset.index.json', original_index)
    report = {key: value for key, value in plan.items() if key not in ('files', 'rejected_documents')}
    report.update(cumulative_removed_documents=original_index['ocr_cleanup']['cumulative_removed_documents'],
        cumulative_removed_bytes=original_index['ocr_cleanup']['cumulative_removed_bytes'])
    report.update(status='complete', quarantine=str(run), index_sha256=digest(root / 'dataset.index.json'), changed_files=state['files'],
        preservation='Rejected document bytes retained verbatim; restore with --restore RUN',
        verification='Original shard SHA256, each removed document SHA256, and filtered shard readback SHA256 verified')
    atomic_json(run / 'report.json', report)
    state['phase'] = 'complete'
    atomic_json(state_path, state)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def restore_cleanup(run):
    plan = json.loads((run / 'plan.json').read_text())
    state_path = run / 'state.json'
    state = json.loads(state_path.read_text())
    root = Path(plan['root'])
    state['phase'] = 'restoring'
    atomic_json(state_path, state)
    for name, status in state['files'].items():
        if status['phase'] == 'restored':
            continue
        source = rooted(root, name)
        pending = run / 'pending' / name
        if status['phase'] == 'ready' and pending.exists():
            os.replace(pending, source)
        elif status['phase'] == 'applied':
            current_hash = digest(source)
            if current_hash == plan['files'][name]['sha256']:
                status['phase'] = 'restored'
                atomic_json(state_path, state)
                continue  # interrupted after replacement during a previous restore
            if current_hash != status['sha256']:
                raise ValueError('Cleaned corpus changed after cleanup: ' + name)
            removed = run / 'removed' / name
            if digest(removed) != status['removed_sha256']:
                raise ValueError('Quarantine checksum mismatch: ' + name)
            staged = run / 'staged' / name
            staged.parent.mkdir(parents=True, exist_ok=True)
            original_hash = hashlib.sha256()
            spec = plan['files'][name]
            offset = 0
            with source.open('rb') as clean, removed.open('rb') as bad, staged.open('wb') as out:
                for item in spec['ranges']:
                    copy_bytes(clean, out, item['offset'] - offset, original_hash)
                    copy_bytes(bad, out, item['bytes'], original_hash)
                    offset = item['offset'] + item['bytes']
                copy_bytes(clean, out, spec['bytes'] - offset, original_hash)
                finish_file(out)
            if original_hash.hexdigest() != spec['sha256']:
                raise ValueError('Restored source checksum mismatch: ' + name)
            os.replace(staged, source)
        elif status['phase'] == 'ready':
            if digest(source) != plan['files'][name]['sha256']:
                raise ValueError('Cannot restore incomplete shard safely: ' + name)
        status['phase'] = 'restored'
        atomic_json(state_path, state)
    for name in sorted(state.get('backups', []), key=lambda item: item == 'dataset.index.json'):
        shutil.copy2(run / 'backup' / name, rooted(root, name))
    state['phase'] = 'restored'
    atomic_json(state_path, state)
    print('Original corpus restored:', root, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--min-ocr', type=float, default=95)
    parser.add_argument('--reject-invalid-ocr', action='store_true', help='Also quarantine OCR documents with missing, nonnumeric or out-of-range scores')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--restore', type=Path)
    args = parser.parse_args()
    if args.restore:
        restore_cleanup(args.restore.resolve())
        return
    if not args.plan:
        parser.error('--plan is required')
    if args.apply:
        if not args.run:
            parser.error('--run is required for --apply')
        apply_cleanup(args.plan.resolve(), args.run.resolve())
    else:
        if not args.root or not 0 <= args.min_ocr <= 100:
            parser.error('--root and a --min-ocr in [0,100] are required')
        plan_cleanup(args.root.resolve(), args.plan.resolve(), args.min_ocr, args.reject_invalid_ocr)


if __name__ == '__main__':
    main()
