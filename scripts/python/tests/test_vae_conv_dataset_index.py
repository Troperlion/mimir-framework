#!/usr/bin/env python3
"""Exercise the real VAEConv launcher with indexed image profiles on CPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, OMP_NUM_THREADS='10', MIMIR_RUNTIME='cpu', MIMIR_RUNTIME_AUTOTUNE='0',
           MIMIR_DISABLE_CUDA='1', MIMIR_DISABLE_ROCM='1', MIMIR_DISABLE_VULKAN='1', MIMIR_DISABLE_OPENCL='1')


def main():
    with tempfile.TemporaryDirectory(prefix='mimir-vae-conv-index-') as temp:
        work = Path(temp)
        data = work/'dataset'; data.mkdir()
        for i in range(5):
            (data/f'image-{i}.ppm').write_bytes(b'P6\n32 32\n255\n'+bytes([40+i*20,80,120])*1024)
        (data/'text.txt').write_text('Texte sans image.')
        def entry(name):
            raw=(data/name).read_bytes()
            return {'path':name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
        def profile(names):
            return {'format':'annotated_images_v1','splits':{'train':[entry(n) for n in names],
                    'validation':[entry('image-3.ppm')],'test':[entry('image-4.ppm')]}}
        manifest={'schema':'mimir.dataset_index','version':1,'default_profile':'annotations','profiles':{
            'annotations':profile(['image-0.ppm','image-1.ppm']), 'selected':profile(['image-2.ppm']),
            'text':{'format':'plain_utf8','splits':{'train':[entry('text.txt')],'validation':[],'test':[]}}}}
        index=data/'dataset.index.json'; index.write_text(json.dumps(manifest))
        common=['--lua','scripts/lua/training/train_vae_conv.lua','--','--no-viz','--cpu-only','--resume','false',
                '--epochs','1','--max-items','1','--image-w','32','--image-h','32',
                '--latent-w','8','--latent-h','8','--latent-c','2','--base-channels','2',
                '--text-cond','false','--resnet','false','--attention','false',
                '--latent-spatial-context','false','--latent-detail-path','false',
                '--enc-norm','none','--dec-norm','none','--perceptual-weight','0',
                '--validate-every-steps','0','--validate-every-epochs','0','--autosave-every-epochs','0',
                '--mem-gb','1','--alloc-gb','1']
        def run(name, args, expected=None):
            output=work/name
            result=subprocess.run([str(ROOT/'run_mimir.sh'),*common,'--out-dir',str(output),*args],
                                  cwd=ROOT,env=ENV,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
            log=result.stdout
            if expected:
                assert expected in log,(name,log)
                assert '✓ Model créé' not in log,(name,log)
            else:
                assert result.returncode==0 and 'Échec exécution Lua' not in log,(name,log)
                assert (output/'final/model/architecture.json').exists(),(name,log)
            return log
        selected=run('selected',['--dataset-index',str(index),'--dataset-profile','selected'])
        assert 'profile=selected split=train' in selected and 'Dataset chargé: 1 items' in selected,selected
        default=run('directory',['--dataset-index',str(data)])
        assert 'profile=annotations split=train' in default and 'Dataset chargé: 2 items' in default,default
        automatic=run('root',['--dataset-root',str(data),'--dataset-profile','selected'])
        assert 'Dataset chargé: 1 items' in automatic,automatic
        legacy=work/'legacy'; legacy.mkdir(); (legacy/'image.ppm').write_bytes((data/'image-0.ppm').read_bytes())
        plain=run('legacy',['--dataset-root',str(legacy)])
        assert 'Dataset chargé: 1 items' in plain,plain
        root_file=run('root-file',['--dataset-root',str(index),'--dataset-profile','selected'])
        assert 'Dataset chargé: 1 items' in root_file,root_file
        run('missing',['--dataset-index'], '--dataset-index nécessite une valeur')
        run('unknown',['--dataset-index',str(index),'--dataset-profile','unknown'],'Profil de dataset inconnu')
        run('text',['--dataset-index',str(index),'--dataset-profile','text'],'annotated_images_v1')
        run('test',['--dataset-index',str(index),'--dataset-split','test'],'uniquement le split train')
        run('conflict',['--dataset-index',str(index),'--dataset-root',str(data)],'pas les deux')
        (data/'image-2.ppm').write_bytes(b'corrupted')
        run('checksum',['--dataset-index',str(index),'--dataset-profile','selected'],'Dataset.load failed')
        print('PASS: actual VAEConv training, explicit file/directory index, profile/default selection, train isolation, missing/conflicting options, format and integrity failures.')


if __name__=='__main__':
    main()
