#!/usr/bin/env python3
"""Real-launcher regression: new profile phases and strict same-profile resume."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, OMP_NUM_THREADS='1', MIMIR_DISABLE_VULKAN='1', MIMIR_DISABLE_OPENCL='1',
           MIMIR_DISABLE_CUDA='1', MIMIR_DISABLE_ROCM='1', MIMIR_RUNTIME_AUTOTUNE='0')

def check(work):
    text = ('alpha beta gamma delta epsilon alphabet abcdefghijklmnopqrstuvwxyz\n' * 100)
    dialogue = ('<SYSTEM>alpha beta\n<USER>alpha beta\n<ASSISTANT>gamma delta alpha beta\n\n' * 100)
    profiles = {}
    for name, content, fmt in [('pretraining', text, 'plain_utf8'), ('dialogues', dialogue, 'causal_dialogue_v1')]:
        path = work / (name + '.txt'); path.write_text(content)
        profiles[name] = dict(format=fmt, splits=dict(train=[dict(path=path.name, bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())], validation=[], test=[]))
    index = work / 'dataset.index.json'
    index.write_text(json.dumps(dict(schema='mimir.dataset_index', version=1, default_profile='pretraining', profiles=profiles)))
    def train(out, profile, epochs=1, source=None, steps=2, extra=(), expect=True):
        args = [str(ROOT/'run_mimir.sh'), '--lua', 'scripts/lua/training/train_causal_lm.lua', '--',
                '--corpus', str(index), '--dataset-profile', profile, '--checkpoint-dir', str(out),
                '--tokenizer', str(out/'tokenizer.json'), '--steps', str(steps), '--epochs', str(epochs),
                '--seq-len','8','--d-model','8','--layers','1','--heads','2','--kv-heads','1',
                '--mlp-hidden','16','--latent-dim','4','--vocab-size','256','--bpe-merges','20',
                '--dataset-sampling','sequential','--dataset-block-bytes','1024','--dataset-steps-per-block','1','--save-every','0',
                '--no-viz','--override','training.validate_every_steps=0']
        if source:
            # The vocabulary can grow append-only; reuse checkpoint capacity.
            position = args.index('--vocab-size')
            del args[position:position+2]
            args += ['--resume-from', str(source)]
        result = subprocess.run(args + list(extra), cwd=ROOT, env=ENV, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        if (result.returncode == 0) != expect: raise AssertionError(result.stdout)
        return result.stdout
    def cfg(out): return json.loads((out/'final/model/architecture.json').read_text())['model_config']
    def opt(out): return json.loads((out/'final/model/training.json').read_text())
    first, second = work/'first', work/'second'
    train(first, 'pretraining')
    original = {str(p.relative_to(first)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in first.rglob('*') if p.is_file()}
    spread = work/'spread'
    train(spread, 'pretraining', epochs=3, source=first/'final', extra=['--dataset-sampling','stratified'])
    assert cfg(spread)['dataset_stream']['sampler_version'] == 2
    assert cfg(spread)['dataset_sampling_transition']['global_step'] == 2
    assert opt(spread)['step'] == 6
    assert original == {str(p.relative_to(first)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in first.rglob('*') if p.is_file()}
    log = train(second, 'dialogues', source=first/'final', steps=3,
                extra=['--optimizer','sgd','--lr','0.0002','--dataset-steps-per-block','64'])
    assert 'nouvelle phase' in log
    c, o = cfg(second), opt(second)
    assert c['dataset_profile']=='dialogues' and c['dataset_stream']['offset']==0
    assert c['finetune_from']['profile']=='pretraining' and c['finetune_from']['global_step']==2
    assert c['dataset_profile_transition'] is False
    assert o['step']==3 and o['total_steps']==3 and o['name']=='sgd'
    assert c['vocab_size']==cfg(first)['vocab_size']
    tensor='tensors/causal_lm/token_embedding_weights.bin'
    before=(first/'final'/tensor).read_bytes();after=(second/'final'/tensor).read_bytes()
    assert len(before)==len(after) and before!=after
    a=struct.unpack('<'+'f'*(len(before)//4),before);b=struct.unpack('<'+'f'*(len(after)//4),after)
    assert max(abs(x-y) for x,y in zip(a,b))<0.01, 'new phase did not start from source weights'

    assert (second/'final/tokenizer/tokenizer.json').read_bytes()==(first/'final/tokenizer/tokenizer.json').read_bytes()
    assert original == {str(p.relative_to(first)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in first.rglob('*') if p.is_file()}
    train(second, 'dialogues', epochs=2, source=second/'final', steps=3,
          extra=['--dataset-steps-per-block','64'])
    assert opt(second)['step']==6 and opt(second)['total_steps']==3
    failure = train(work/'bad', 'pretraining', source=first/'final',
                    extra=['--dataset-block-bytes','2048'], expect=False)
    assert 'block size changed' in failure, failure
    failure = train(first, 'dialogues', source=first/'final', expect=False)
    assert 'nouveau --checkpoint-dir' in failure, failure
    failure = train(work/'bad-shape', 'dialogues', source=first/'final',
                    extra=['--d-model','16'], expect=False)
    assert 'topologie' in failure, failure
    # A changed index requires explicit permission even for the same profile.
    document = json.loads(index.read_text())
    path = work/'pretraining.txt'
    path.write_text(text + 'alpha beta gamma delta\n')
    entry = document['profiles']['pretraining']['splits']['train'][0]
    entry.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    index.write_text(json.dumps(document))
    failure = train(work/'strict-index', 'pretraining', source=first/'final', epochs=2, expect=False)
    assert 'index/profile differs' in failure, failure
    forced = work/'forced'
    log = train(forced, 'pretraining', source=first/'final', epochs=2, extra=['--force'])
    assert '--force: index modifié accepté' in log
    assert opt(forced)['step'] == 4
    assert cfg(forced)['dataset_forced_resume'] is True
    assert cfg(forced)['dataset_index_identity'] != cfg(first)['dataset_index_identity']
    assert (forced/'final/tokenizer/tokenizer.json').read_bytes() == (first/'final/tokenizer/tokenizer.json').read_bytes()
    train(forced, 'pretraining', source=forced/'final', epochs=3)
    assert opt(forced)['step'] == 6
    assert cfg(forced)['dataset_force_resume'] is False
    assert cfg(forced)['dataset_forced_resume'] is False
    # The permission must not survive in a checkpoint after another index edit.
    document['description'] = 'another index revision'
    index.write_text(json.dumps(document))
    failure = train(work/'force-not-sticky', 'pretraining', source=forced/'final', epochs=4, expect=False)
    assert 'index/profile differs' in failure, failure
    failure = train(work/'force-bad-shape', 'pretraining', source=forced/'final', epochs=4,
                    extra=['--force', '--d-model', '16'], expect=False)
    assert 'topologie' in failure, failure
    # Scan every TRAIN shard, including symbols absent from the bootstrap block.
    # Zero additional optimizer steps expose exact parameter/state preservation.
    late = work/'late-unicode.txt'
    late.write_text(' '.join(chr(0x4e00+i) for i in range(300)) + ' Ω漢Ψ 🙂 alpha beta\n')
    document['profiles']['pretraining']['splits']['train'].append(dict(
        path=late.name, bytes=late.stat().st_size, sha256=hashlib.sha256(late.read_bytes()).hexdigest()))
    heldout = work/'heldout-unicode.txt'
    heldout.write_text('𐍈 alpha beta gamma\n')
    document['profiles']['pretraining']['splits']['validation'] = [dict(
        path=heldout.name, bytes=heldout.stat().st_size, sha256=hashlib.sha256(heldout.read_bytes()).hexdigest())]
    index.write_text(json.dumps(document))
    grown = work/'grown'
    log = train(grown, 'pretraining', source=first/'final', epochs=1, extra=['--force'])
    old_tokens = json.loads((first/'final/tokenizer/tokenizer.json').read_text())
    new_tokens = json.loads((grown/'final/tokenizer/tokenizer.json').read_text())
    assert all(new_tokens['vocab'][token] == token_id for token, token_id in old_tokens['vocab'].items())
    assert old_tokens['bpe_merges'] == new_tokens['bpe_merges'], 'force relearned BPE'
    assert any('漢' in token for token in new_tokens['vocab'])
    assert any('🙂' in token for token in new_tokens['vocab'])
    assert any('𐍈' in token for token in new_tokens['vocab']), 'full dataset scan missed validation vocabulary'
    assert cfg(grown)['tokenizer_appended_tokens'] > 0
    assert cfg(grown)['vocab_size'] > cfg(first)['vocab_size']
    assert opt(grown)['step'] == opt(first)['step'] == 2
    for original_tensor in (first/'final/tensors').rglob('*.bin'):
        relative = original_tensor.relative_to(first/'final')
        if 'optimizer' in str(relative):
            continue
        original_bytes = original_tensor.read_bytes()
        restored_bytes = (grown/'final'/relative).read_bytes()
        if relative == Path(tensor):
            assert len(restored_bytes) > len(original_bytes)
            assert restored_bytes[:len(original_bytes)] == original_bytes, 'existing embeddings changed'
        else:
            assert restored_bytes == original_bytes, str(relative)
    old_layout = opt(first)['parameter_layout']
    new_layout = {block['name']: block for block in opt(grown)['parameter_layout']}
    for moment in ['m', 'v']:
        old_data = (first/f'final/tensors/optimizer/{moment}.bin').read_bytes()
        new_data = (grown/f'final/tensors/optimizer/{moment}.bin').read_bytes()
        for block in old_layout:
            expanded = new_layout[block['name']]
            a, b = block['offset']*4, expanded['offset']*4
            assert new_data[b:b+block['size']*4] == old_data[a:a+block['size']*4]
            assert new_data[b+block['size']*4:b+expanded['size']*4] == bytes((expanded['size']-block['size'])*4)
    assert original == {str(p.relative_to(first)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in first.rglob('*') if p.is_file()}, 'source checkpoint modified'
    # The enlarged checkpoint must resume normally without reapplying --force.
    train(grown, 'pretraining', source=grown/'final', epochs=2)
    assert opt(grown)['step'] == 4
    assert cfg(grown)['tokenizer_appended_tokens'] == 0
    print('CAUSAL_APPEND_VOCAB_OK full training scan, IDs/merges/weights preserved, all split vocabulary, enlarged resume')
    print('CAUSAL_FORCE_RESUME_OK changed index accepted explicitly, optimizer/BPE retained, strict default restored')
    print('CAUSAL_PROFILE_TRANSITION_OK weights/tokenizer reuse phase reset optimizer reset strict resume source preserved')

if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='mimir-profile-transition-') as temp:
        check(Path(temp))
