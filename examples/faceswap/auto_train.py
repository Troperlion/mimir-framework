"""Prépare des recadrages source et entraîne le VAEConv natif pour le transfert."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

# Empreinte de la préparation source v1 : conserver ses checkpoints existants.
SOURCE_PREPARATION_V1 = "4d6eb4097f64df5b20237da8a121aaafd25f6f95f33dc9cc356eb8834398064b"


def cpu_environment(threads):
    return dict(os.environ, OMP_NUM_THREADS=str(threads), MIMIR_RUNTIME='cpu',
                MIMIR_DISABLE_CUDA='1', MIMIR_DISABLE_ROCM='1',
                MIMIR_DISABLE_OPENCL='1', MIMIR_DISABLE_VULKAN='1',
                MIMIR_RUNTIME_AUTOTUNE='0')


def train_source(cv2, image, rectangle, root, directory, epochs, size, threads, base_channels=16, latent_channels=32, prepared=None):
    """Retourne un checkpoint complet, ou reprend le run correspondant à la source."""
    import fcntl
    crop = None
    if prepared is None:
        x, y, w, h = map(int, rectangle.split(','))
        crop = cv2.resize(image[y:y+h, x:x+w], (size, size), interpolation=cv2.INTER_AREA)
    recipe = dict(version=1, preparation_sha256=SOURCE_PREPARATION_V1, epochs=epochs, size=size, base_channels=base_channels, latent_c=latent_channels,
                  lr=0.001, seed=4242, objective='source_face_reconstruction',
                  training_script_sha256=hashlib.sha256(
                      (root/'scripts/lua/training/train_vae_conv.lua').read_bytes()).hexdigest())
    # Conserver l'identité des runs source existants : cette branche est inchangée.
    if prepared is None:
        payload = crop.tobytes()
    else:
        recipe.update(version=2, preparation_sha256=prepared['identity'],
                      objective='person_face_dataset_reconstruction', images=prepared['count'])
        payload = prepared['identity'].encode()
    identity = hashlib.sha256(payload + json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    run = directory.resolve()/identity[:16]
    run.mkdir(parents=True, exist_ok=True)
    # Un même run ne doit pas être entraîné par deux processus simultanément.
    with (run/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        checkpoint = run/'model'/'final'
        completed = run/'completed.json'
        if completed.exists():
            state = json.loads(completed.read_text())
            if state.get('identity') != identity or not (checkpoint/'manifest.json').is_file():
                raise RuntimeError(f'checkpoint automatique incomplet : {run}')
            print(f'AUTO_TRAIN_REUSE {checkpoint}', flush=True)
            return checkpoint
        if prepared is None:
            data = run/'dataset'
            data.mkdir(exist_ok=True)
            # Petites variations de luminosité : toutes gardent la même identité.
            for i, gain in enumerate((1.0, 0.95, 1.05)):
                sample = cv2.convertScaleAbs(crop, alpha=gain)
                if not cv2.imwrite(str(data/f'source_{i}.png'), sample):
                    raise RuntimeError('échec de préparation des visages')
        else:
            data = Path(prepared['directory'])
        (run/'recipe.json').write_text(json.dumps(dict(recipe, identity=identity), indent=2)+'\n')
        model = run/'model'
        # Model.train reçoit un nombre d'époques supplémentaires sur reprise.
        # Le budget demandé ici est un total, pas un nouvel entraînement complet.
        def progress(path):
            if not (path/'manifest.json').is_file():
                return (0, 0)
            training = path/'model'/'training.json'
            if not training.is_file():
                raise RuntimeError(f'état de reprise absent : {training}')
            loop = json.loads(training.read_text()).get('loop', {})
            return (int(loop.get('completed_epochs', 0)), int(loop.get('global_step', 0)))
        candidates = [checkpoint, *model.glob('epoch_*'), *model.glob('step_*'), *model.glob('step-*')]
        finished = max((progress(path)[0] for path in candidates), default=0)
        remaining = max(0, epochs-finished)
        if remaining == 0:
            if progress(checkpoint)[0] < epochs:
                raise RuntimeError(f'budget atteint sans checkpoint final publié : {model}')
            temporary = run/'completed.tmp'
            temporary.write_text(json.dumps(dict(identity=identity, checkpoint=str(checkpoint)), indent=2)+'\n')
            temporary.replace(completed)
            print(f'AUTO_TRAIN_RECOVERED {checkpoint}', flush=True)
            return checkpoint
        command = [str(root/'run_mimir.sh'), '--lua', 'scripts/lua/training/train_vae_conv.lua', '--',
                   '--dataset-root', str(data), '--out-dir', str(model), '--resume', 'true',
                   '--epochs', str(remaining), '--lr', str(recipe['lr']), '--seed', '4242',
                   '--image-w', str(size), '--image-h', str(size), '--image-c', '3',
                   '--latent-w', str(size//8), '--latent-h', str(size//8), '--latent-c', str(latent_channels),
                   '--base-channels', str(base_channels), '--conv-mode', '2d', '--cpu-only', 'true',
                   '--enc-norm', 'none', '--dec-norm', 'none', '--resnet', 'false', '--attn', 'false',
                   '--text-cond', 'false', '--d-model', '0', '--skip-connections', 'false',
                   '--encoder-prior', 'false', '--latent-spatial-context', 'false',
                   '--latent-detail-path', 'false', '--stochastic-latent', 'false', '--kl-beta', '0',
                   '--recon-loss', 'mse', '--lr-warmup-steps', '0', '--weight-decay', '0',
                   '--decay-strategy', 'none', '--perceptual-weight', '0',
                   '--marker-wass-scale', '0', '--marker-temp-scale', '0',
                   '--validate-every-steps', '0', '--validate-holdout', 'false',
                   '--backbone-ready', 'false', '--fpga-validation', 'false',
                   '--autosave-every-epochs', '20', '--mem-gb', '2', '--alloc-gb', '2',
                   '--log-every', '50',
                   '--no-viz', '--no-htop']
        (run/'command.json').write_text(json.dumps(command, indent=2)+'\n')
        log_path = run/'train.log'
        print(f'AUTO_TRAIN_START epochs={epochs} image={size} base={base_channels} latent={latent_channels} CPU threads={threads}\nJournal : {log_path}', flush=True)
        with log_path.open('a') as log:
            result = subprocess.run(command, cwd=root, env=cpu_environment(threads),
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not (checkpoint/'manifest.json').is_file():
            tail = '\n'.join(log_path.read_text(errors='replace').splitlines()[-25:])
            raise RuntimeError(f'entraînement échoué ({result.returncode}) : {log_path}\n{tail}')
        if progress(checkpoint)[0] < epochs:
            raise RuntimeError(f'entraînement interrompu avant le budget demandé : {log_path}')
        temporary = run/'completed.tmp'
        temporary.write_text(json.dumps(dict(identity=identity, checkpoint=str(checkpoint)), indent=2)+'\n')
        temporary.replace(completed)
        print(f'AUTO_TRAIN_OK {checkpoint}', flush=True)
        return checkpoint
