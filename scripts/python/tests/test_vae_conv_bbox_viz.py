#!/usr/bin/env python3
"""Compare real CPU VAEConv training with/without Viz and traced masks.

Requires the native binary and an accessible desktop display for --viz.
Launcher wall time includes startup/calibration. Step metrics, when published
by the monitor, are reported separately.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[3]
ENV=dict(os.environ,OMP_NUM_THREADS='10',MIMIR_RUNTIME='cpu',MIMIR_RUNTIME_AUTOTUNE='0',
         MIMIR_DISABLE_CUDA='1',MIMIR_DISABLE_ROCM='1',MIMIR_DISABLE_VULKAN='1',MIMIR_DISABLE_OPENCL='1',
         LIBGL_ALWAYS_SOFTWARE='1',MIMIR_PLANNER_FUSION='0',MIMIR_ENABLE_FUSION_TRAIN='0')


def main():
    with tempfile.TemporaryDirectory(prefix='mimir-bbox-viz-') as tmp:
        work=Path(tmp)
        wrapper=work/'run.lua'
        wrapper.write_text('dofile(ROOTWORK.."/scripts/lua/training/train_vae_conv.lua")\n'
                           'print("NATIVE_VIZ_OPEN",tostring(Mimir.Viz.is_open()))\n'
                           'Mimir.Viz.set_enabled(false)\n')
        for annotated in (False,True):
            data=work/('annotated' if annotated else 'plain');data.mkdir()
            entries=[]
            for i in range(4):
                image=data/f'image-{i}.ppm';image.write_bytes(b'P6\n64 64\n255\n'+bytes([40+i*20,80,120])*4096)
                def spec(path):
                    raw=path.read_bytes()
                    return {'path':path.name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
                entry=spec(image)
                if annotated:
                    polygon=[[.5+.4*math.cos(j*math.tau/96),.5+.4*math.sin(j*math.tau/96)] for j in range(96)]
                    sidecar=image.with_suffix('.json')
                    sidecar.write_text(json.dumps({'image':image.name,'captions':{'primary':'Personne.'},'entities':[
                        {'id':'person','phrase':'Personne','role':'primary_subject','bbox':[.1,.1,.9,.9],
                         'mask':{'type':'polygon','points':polygon}}],'relations':[]}))
                    entry['annotation']={**spec(sidecar),'format':'mimir_annotation'}
                entries.append(entry)
            (data/'dataset.index.json').write_text(json.dumps({'schema':'mimir.dataset_index','version':1,
                'default_profile':'annotations','profiles':{'annotations':{'format':'annotated_images_v1',
                'splits':{'train':entries,'validation':[],'test':[]}}}}))
        tensors={}
        for annotated in (False,True):
            for viz in (False,True):
                name=('annotated' if annotated else 'plain')+('-viz' if viz else '-headless')
                output=work/name
                args=[str(ROOT/'run_mimir.sh'),'--lua',str(wrapper),'--',
                      '--dataset-index',str(work/('annotated' if annotated else 'plain')),
                      '--out-dir',str(output),'--csv-file',str(output/'metrics.csv'),'--resume','false','--epochs','1','--max-items','4',
                      '--image-w','64','--image-h','64','--latent-w','8','--latent-h','8','--latent-c','2',
                      '--base-channels','2','--enc-norm','none','--dec-norm','none','--resnet','false',
                      '--attention','false','--latent-spatial-context','false','--latent-detail-path','false',
                      '--dropout','0','--text-cond','false','--stochastic-latent','false','--perceptual-weight','0',
                      '--validate-every-steps','0','--validate-every-epochs','0','--autosave-every-epochs','0',
                      '--seed','42','--log-every','1','--cpu-only','--mem-gb','1','--alloc-gb','1',
                      '--viz' if viz else '--no-viz']
                started=time.perf_counter()
                run=subprocess.run(args,cwd=ROOT,env=ENV,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
                assert run.returncode==0 and 'Échec exécution Lua' not in run.stdout,(name,run.stdout)
                if viz:
                    assert 'NATIVE_VIZ_OPEN\ttrue' in run.stdout,(name,run.stdout)
                    assert 'Failed to open X11' not in run.stdout and 'viz init failed' not in run.stdout.lower(),run.stdout
                final=output/'final'
                weights={str(p.relative_to(final)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in final.rglob('*') if p.is_file() and p.suffix not in ('.json','.txt','.md')}
                assert weights,(name,run.stdout)
                tensors[annotated,viz]=weights
                rows=[]
                for path in output.rglob('*.csv'):
                    with path.open() as stream:
                        for row in csv.DictReader(stream):
                            if row.get('batch_time_ms'):rows.append(float(row['batch_time_ms']))
                print(name,'launcher_wall_s=',round(time.perf_counter()-started,3),'batch_time_ms=',rows or None,flush=True)
            assert tensors[annotated,False]==tensors[annotated,True], 'Viz changed training tensors'
        print('PASS: actual VAEConv launcher, four CPU training runs, native Viz with/without traced annotations, identical training tensors with Viz enabled/disabled.')


if __name__=='__main__':main()
