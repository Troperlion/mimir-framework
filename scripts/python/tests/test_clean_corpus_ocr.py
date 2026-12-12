#!/usr/bin/env python3
"""Exercise reversible OCR cleanup against real byte offsets, aliases and held-out copies."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('clean_ocr', Path(__file__).parents[1] / 'tools/clean_corpus_ocr.py')
cleaner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cleaner)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class CleanupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='mimir-ocr-clean-')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / 'corpus'
        self.root.mkdir()
        self.plan_path = self.base / 'plan.json'
        self.run = self.root / '.ocr-cleanup/strict-95'
        self.docs = []
        contents = {}
        for split, scores in (('train', [None, 75, 94.9, 95, 100, 'unknown']), ('validation', [80, 98])):
            name = f'{split}/fr-00001.txt'
            data = bytearray()
            for i, score in enumerate(scores):
                body = (f'{split} document {i} score {score} : texte français, équations x²+y² et ponctuation. ' * 5).encode()
                record = dict(file=name, offset=len(data), bytes=len(body)+2, sha256=sha(body),
                    source='wikimedia/wikipedia' if score is None else cleaner.OCR_SOURCE,
                    original_metadata={'ocr': score}, title=f'Document {split} {i}', id=f'{split}-{i}')
                self.docs.append(record)
                data.extend(body+b'\n\n')
            contents[name] = bytes(data)
        contents['demarrage-32Mo.txt'] = contents['train/fr-00001.txt']
        eval_docs = []
        heldout = [doc for doc in self.docs if doc['file'].startswith('validation/')]
        data = bytearray()
        for doc in heldout:
            copied = dict(doc, original={key: doc[key] for key in ('file', 'offset', 'bytes')},
                file='evaluation/heldout.txt', offset=len(data))
            eval_docs.append(copied)
            data.extend(contents[doc['file']][doc['offset']:doc['offset']+doc['bytes']])
        contents['evaluation/heldout.txt'] = bytes(data)
        for name, data in contents.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        def write_metadata(name, docs):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(''.join(json.dumps(doc, ensure_ascii=False)+'\n' for doc in docs))
        write_metadata('metadata/documents.jsonl', self.docs)
        write_metadata('evaluation/documents.jsonl', eval_docs)
        write_metadata('evaluation/heldout-catalog.jsonl', heldout)
        entry = lambda name: dict(path=name, bytes=len(contents[name]), sha256=sha(contents[name]))
        profile = dict(splits=dict(train=[entry('train/fr-00001.txt')], validation=[entry('validation/fr-00001.txt')], test=[]))
        index = dict(profiles=dict(pretraining=profile, alias=profile,
            starter=dict(splits=dict(train=[entry('demarrage-32Mo.txt')], validation=[entry('evaluation/heldout.txt')], test=[]))))
        (self.root / 'dataset.index.json').write_text(json.dumps(index)+'\n')
        stats = dict(documents=len(self.docs), bytes=sum(d['bytes'] for d in self.docs), sources={}, splits={}, demarrage_bytes=len(contents['demarrage-32Mo.txt']))
        for doc in self.docs:
            for group, key in ((stats['sources'], doc['source']), (stats['splits'], doc['file'].split('/')[0])):
                item = group.setdefault(key, dict(documents=0, bytes=0))
                item['documents'] += 1
                item['bytes'] += doc['bytes']
        (self.root / 'status.json').write_text(json.dumps(stats)+'\n')
        (self.root / 'README.md').write_text('Original dataset documentation\n')
        (self.root / 'SHA256SUMS').write_text(''.join(sha(data)+'  '+name+'\n' for name, data in contents.items()))
        (self.root / 'evaluation/SHA256SUMS').write_text(sha(contents['evaluation/heldout.txt'])+'  heldout.txt\n')
        with sqlite3.connect(self.root / 'metadata/dedup.sqlite') as db:
            db.execute('CREATE TABLE hashes (hash BLOB PRIMARY KEY) WITHOUT ROWID')
            db.executemany('INSERT INTO hashes VALUES (?)', ((bytes.fromhex(doc['sha256']),) for doc in self.docs))
        self.original = {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.silence = contextlib.redirect_stdout(io.StringIO())
        self.silence.__enter__()
        self.addCleanup(self.silence.__exit__, None, None, None)

    def plan(self):
        return cleaner.plan_cleanup(self.root, self.plan_path, 95)

    def verify_clean(self, expected_documents=5):
        index = json.loads((self.root / 'dataset.index.json').read_text())
        for profile in index['profiles'].values():
            for entries in profile['splits'].values():
                for entry in entries:
                    data = (self.root / entry['path']).read_bytes()
                    self.assertEqual(len(data), entry['bytes'])
                    self.assertEqual(sha(data), entry['sha256'])
        for name in ('metadata/documents.jsonl', 'evaluation/documents.jsonl', 'evaluation/heldout-catalog.jsonl'):
            for line in (self.root / name).read_text().splitlines():
                doc = json.loads(line)
                self.assertFalse(cleaner.rejected(doc, 95))
                data = (self.root / doc['file']).read_bytes()[doc['offset']:doc['offset']+doc['bytes']]
                self.assertEqual(sha(data[:-2]), doc['sha256'])
                if 'original' in doc:
                    origin = doc['original']
                    data = (self.root / origin['file']).read_bytes()[origin['offset']:origin['offset']+origin['bytes']]
                    self.assertEqual(sha(data[:-2]), doc['sha256'])
        with sqlite3.connect(self.root / 'metadata/dedup.sqlite') as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM hashes').fetchone()[0], expected_documents)
        for sums_name in ('SHA256SUMS', 'evaluation/SHA256SUMS'):
            for line in (self.root / sums_name).read_text().splitlines():
                checksum, name = line.split(None, 1)
                self.assertEqual(cleaner.digest(self.root / Path(sums_name).parent / name), checksum)

    def verify_restored(self):
        for name, data in self.original.items():
            self.assertEqual((self.root / name).read_bytes(), data, name)

    def test_plan_apply_restore(self):
        plan = self.plan()
        self.assertEqual(plan['removed_documents'], 3)
        self.assertEqual(plan['unknown_ocr_documents'], 1)
        self.verify_restored()  # planning must not mutate any source
        cleaner.apply_cleanup(self.plan_path, self.run)
        self.verify_clean()
        cleaner.apply_cleanup(self.plan_path, self.run)  # idempotent resume
        self.verify_clean()
        cleaner.restore_cleanup(self.run)
        self.verify_restored()
        cleaner.restore_cleanup(self.run)
        self.verify_restored()

    def test_strict_unknown_scores_quarantined(self):
        plan = cleaner.plan_cleanup(self.root, self.plan_path, 95, True)
        self.assertEqual(plan['removed_documents'], 4)
        cleaner.apply_cleanup(self.plan_path, self.run)
        self.verify_clean(expected_documents=4)
        cleaner.restore_cleanup(self.run)
        self.verify_restored()

    def test_resume_between_atomic_renames(self):
        self.plan()
        rename = cleaner.os.replace
        interrupted = [False]
        def crash(source, target):
            rename(source, target)
            if Path(source) == self.root / 'demarrage-32Mo.txt' and not interrupted[0]:
                interrupted[0] = True
                raise RuntimeError('simulated power loss after original rename')
        with patch.object(cleaner.os, 'replace', crash):
            with self.assertRaisesRegex(RuntimeError, 'power loss'):
                cleaner.apply_cleanup(self.plan_path, self.run)
        cleaner.apply_cleanup(self.plan_path, self.run)
        self.verify_clean()
        cleaner.restore_cleanup(self.run)
        self.verify_restored()

    def test_resume_restore_after_replacement(self):
        self.plan()
        cleaner.apply_cleanup(self.plan_path, self.run)
        rename = cleaner.os.replace
        interrupted = [False]
        def crash(source, target):
            rename(source, target)
            if Path(source).is_relative_to(self.run / 'staged') and not interrupted[0]:
                interrupted[0] = True
                raise RuntimeError('simulated restore interruption')
        with patch.object(cleaner.os, 'replace', crash):
            with self.assertRaisesRegex(RuntimeError, 'restore interruption'):
                cleaner.restore_cleanup(self.run)
        cleaner.restore_cleanup(self.run)
        self.verify_restored()

    def test_index_drift_rejected(self):
        self.plan()
        (self.root / 'dataset.index.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'index changed'):
            cleaner.apply_cleanup(self.plan_path, self.run)
        self.assertEqual((self.root / 'train/fr-00001.txt').read_bytes(), self.original['train/fr-00001.txt'])

    def test_corrupt_document_offsets_rejected_before_replacement(self):
        plan = self.plan()
        plan['files']['demarrage-32Mo.txt']['ranges'][0]['offset'] += 1
        self.plan_path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'boundary/hash mismatch'):
            cleaner.apply_cleanup(self.plan_path, self.run)
        self.verify_restored()


if __name__ == '__main__':
    unittest.main()
