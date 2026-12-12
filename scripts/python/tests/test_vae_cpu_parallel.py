#!/usr/bin/env python3
"""Real VAEConv/VAEText CPU launchers: scoped parallel GEMMs and tensor parity.

Timings distinguish model setup from native training; no causal model is changed.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import statistics
import tempfile

ROOT=Path(__file__).resolve().parents[3]
ENV=dict(os.environ,OMP_NUM_THREADS='10',MIMIR_RUNTIME_AUTOTUNE='0',MIMIR_RUNTIME='cpu',
         MIMIR_DISABLE_ROCM='1',MIMIR_DISABLE_CUDA='1',MIMIR_DISABLE_OPENCL='1',MIMIR_DISABLE_VULKAN='1')


def main():
    with tempfile.TemporaryDirectory(prefix='mimir-vae-cpu-') as tmp:
        large=os.environ.get('MIMIR_VAE_BENCH_LARGE')=='1'
        side=192 if large else 96
        width=256 if large else 128
        vocabulary=8192 if large else 2048
        word_count=6000 if large else 1000
        work=Path(tmp);images=work/'images';images.mkdir();text=work/'text';text.mkdir()
        for i in range(4):
            (images/f'{i}.ppm').write_bytes(b'P6\n96 96\n255\n'+bytes([40+i*20,80,120])*9216)
            (text/f'{i}.txt').write_text(('word1 word2 word3 word4 word5 word6 word7 word8 '*16)+'\n')
        bootstrap=work/'bootstrap.lua';base=work/'base.json'
        bootstrap.write_text('assert(Mimir.Tokenizer.create('+str(vocabulary)+'))\nlocal words={}\nfor i=1,'+str(word_count)+' do words[i]="word"..i end\nassert(Mimir.Tokenizer.ensure_vocab_from_text(table.concat(words," ")))\nassert(Mimir.Tokenizer.save('+json.dumps(str(base))+'))\n')
        def execute(script,args,baseline=False):
            environment=dict(ENV)
            if baseline and os.environ.get('MIMIR_VAE_BASELINE'):
                environment['MIMIR_EXECUTABLE']=os.environ['MIMIR_VAE_BASELINE']
            result=subprocess.run([str(ROOT/'run_mimir.sh'),'--lua',str(script),'--',*map(str,args)],
                                  cwd=ROOT,env=environment,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
            assert result.returncode==0 and 'Échec exécution Lua' not in result.stdout,result.stdout[-8000:]
            return result.stdout
        execute(bootstrap,[])
        wrapper=work/'train.lua'
        wrapper.write_text('''
local A=dofile(ROOTWORK..'/scripts/lua/modules/args.lua');local o=A.parse(arg)
local create=Mimir.Model.create
Mimir.Model.create=function(name,cfg) cfg.vae_cpu_parallel_matmul=o.parallel~='false';local t=Mimir.Benchmark.now();local a,b=create(name,cfg);print('VAE_CREATE_MS',(Mimir.Benchmark.now()-t)*1000);return a,b end
for _,key in ipairs({'allocate_params','init_weights','train'}) do
  local native=Mimir.Model[key]
  Mimir.Model[key]=function(...) local t=Mimir.Benchmark.now();local a,b=native(...);print('VAE_PHASE_MS',key,(Mimir.Benchmark.now()-t)*1000);return a,b end
end
dofile(ROOTWORK..'/scripts/lua/training/'..o.script)
''')
        for kind in ['vae_conv','vae_text']:
            weights={};reference=None;samples={'false':[], 'true':[]}
            repeats=int(os.environ.get('MIMIR_VAE_BENCH_REPEATS','3'))
            order=[mode for repeat in range(repeats) for mode in
                   (['false','true'] if repeat%2==0 else ['true','false'])]
            for parallel in order:
                output=work/(kind+'-'+parallel+'-'+str(len(samples[parallel])))
                flags=['--script','train_vae_conv.lua' if kind=='vae_conv' else 'train_vae_texte.lua',
                       '--parallel',parallel,'--dataset-root',images if kind=='vae_conv' else text,
                       '--out-dir',output,'--base-tokenizer',base,'--resume','false','--epochs','2',
                       '--seed','42','--log-every','1','--no-viz','--hw','true',
                       '--stochastic-latent','false','--dropout','0','--validate-every-steps','0',
                       '--validate-every-epochs','0','--validate-holdout','false','--autosave-every-epochs','0',
                       '--mem-gb','2','--alloc-gb','2']
                if kind=='vae_conv':flags+=['--image-w',str(side),'--image-h',str(side),'--latent-w',str(side//8),'--latent-h',str(side//8),
                    '--latent-c','8','--base-channels',os.environ.get('MIMIR_VAE_BENCH_CHANNELS','16' if large else '8'),'--resnet','false','--attention','false',
                    '--enc-norm','none','--dec-norm','none','--perceptual-weight','0','--text-cond','false']
                else:flags+=['--seq-len','64' if large else '32','--d-model',str(width),'--layers','1','--heads','4','--mlp-hidden',str(width*2),
                    '--latent-tokens','4','--proj-dim','64','--max-vocab',str(vocabulary),'--text-mask-ratio','0',
                    '--enable-context-heads','false','--enable-conditional-encoder','false','--steps-per-epoch','6']
                log=execute(wrapper,flags,parallel=='false')
                if os.environ.get('MIMIR_VAE_BENCH_LOGS'):
                    Path('/tmp/'+kind+'-parallel-'+parallel+'.log').write_text(log)
                timing={key:float(value) for key,value in re.findall(r'VAE_PHASE_MS\s+(\w+)\s+([\d.]+)',log)}
                assert 'train' in timing,log[-3000:]
                samples[parallel].append(timing)
                final=output/'final'
                weights[parallel]={str(p.relative_to(final)):hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in final.rglob('*.bin')}
                assert weights[parallel],log[-3000:]
                if reference is None: reference=weights[parallel]
                assert weights[parallel]==reference,kind+': training tensors/optimizer changed'
                print(kind,'parallel='+parallel,json.dumps(timing),flush=True)
            assert weights['false']==weights['true'],kind+': parallel GEMMs changed training tensors/optimizer'
            timings={mode:statistics.median(sample['train'] for sample in values)
                     for mode,values in samples.items()}
            print('PASS:',kind,'bitwise-identical weights and optimizer; median train ms=',
                  json.dumps(timings),'ratio=',round(timings['false']/timings['true'],3),flush=True)


if __name__=='__main__':main()
