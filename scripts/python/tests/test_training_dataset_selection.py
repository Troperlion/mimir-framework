#!/usr/bin/env python3
"""Validate every training entry point's dataset selection with native loading.

Selection probes stop explicitly before training. Separate regressions train
VAEConv, VAEText, causal LM, GAN and T5/Lumen end to end.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[3]
ENV=dict(os.environ,OMP_NUM_THREADS='1',MIMIR_RUNTIME='cpu',MIMIR_RUNTIME_AUTOTUNE='0',
         MIMIR_DISABLE_CUDA='1',MIMIR_DISABLE_ROCM='1',MIMIR_DISABLE_OPENCL='1',MIMIR_DISABLE_VULKAN='1')


def main():
    with tempfile.TemporaryDirectory(prefix='mimir-training-selection-') as tmp:
        work=Path(tmp);data=work/'data';data.mkdir();legacy=work/'legacy';legacy.mkdir()
        entries=[]
        for i in range(4):
            image=data/f'image-{i}.ppm';image.write_bytes(b'P6\n32 32\n255\n'+bytes([40+i*20,80,120])*1024)
            annotation=image.with_suffix('.json');annotation.write_text(json.dumps({'image':image.name,
                'captions':{'primary':'Alice' if i%2==0 else 'Bob'},'entities':[{'id':'person','phrase':'person','role':'primary_subject','bbox':[.1,.1,.8,.8]}]}))
            def spec(p):
                raw=p.read_bytes();return {'path':p.name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            entries.append({**spec(image),'annotation':{**spec(annotation),'format':'mimir_annotation'}})
        (legacy/'image.ppm').write_bytes((data/'image-0.ppm').read_bytes())
        (legacy/'image.json').write_text(json.dumps({'image':'image.ppm','captions':{'primary':'person'},'entities':[]}))
        train=data/'train.txt';train.write_text('alpha beta gamma delta '*64)
        heldout=data/'heldout.txt';heldout.write_text('HELDOUT_ONLY_SENTINEL '*64)
        def image_profile(files):return {'format':'annotated_images_v1','splits':{'train':files,'validation':[entries[2]],'test':[entries[3]]}}
        manifest={'schema':'mimir.dataset_index','version':1,'default_profile':'images','profiles':{
            'images':image_profile(entries[:2]),'chosen':image_profile([entries[1]]),
            'text':{'format':'plain_utf8','splits':{'train':[spec(train)],'validation':[spec(heldout)],'test':[]}}}}
        index=data/'dataset.index.json';index.write_text(json.dumps(manifest))
        tokenizer=work/'base.json'
        bootstrap=work/'bootstrap.lua';bootstrap.write_text(f'''assert(Mimir.Tokenizer.create(128))
assert(Mimir.Tokenizer.ensure_vocab_from_text("alpha beta gamma delta mass person tree"))
assert(Mimir.Tokenizer.save({json.dumps(str(tokenizer))}))
''')
        def run(script,args=(),expected=None):
            r=subprocess.run([str(ROOT/'run_mimir.sh'),'--lua',str(script),'--',*map(str,args)],
                             cwd=ROOT,env=ENV,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
            if expected:assert expected in r.stdout,(script,args,r.stdout[-6500:])
            else:assert r.returncode==0 and 'Échec exécution Lua' not in r.stdout,(script,r.stdout[-6500:])
            return r.stdout
        run(bootstrap)
        checks=work/'selection-checks.lua'
        checks.write_text("local D=dofile(ROOTWORK..'/scripts/lua/modules/training_dataset.lua')\n"+
            "local index="+json.dumps(str(index))+";local data="+json.dumps(str(data))+";local legacy="+json.dumps(str(legacy))+"\n"+            """
local formats={'annotated_images_v1'}
local s=D.resolve({['dataset-index']=index,['dataset-profile']='chosen'},{formats=formats})
assert(s.root==data and s.profile=='chosen' and s.split=='train')
local ok,n=D.load(s,32,32,1,false,nil,64,true);assert(ok,n);assert(n==1)
s=D.resolve({}, {config={index=index,profile='chosen'},formats=formats});assert(s.source==index and s.profile=='chosen')
s=D.resolve({['dataset.index']=index,['dataset.profile']='chosen'}, {default=legacy,formats=formats});assert(s.index==index and s.profile=='chosen')
s=D.resolve({['dataset-root']=legacy}, {config={index=index},formats=formats});assert(s.source==legacy and not s.index)
for _,opts in ipairs({{['dataset-index']=true},{['dataset-index']=index,['dataset-profile']='missing'},
    {['dataset-index']=index,['dataset-split']='test'},{['dataset-root']=legacy,['dataset-profile']='chosen'},
    {['dataset-index']=index,['dataset-root']=legacy}}) do
  assert(not pcall(D.resolve,opts,{formats=formats}))
end
assert(not pcall(D.resolve,{['dataset-index']=index,['dataset-profile']='text'},{formats=formats}))
print('TRAINING_DATASET_MODULE_OK')
""")
        run(checks)
        for name in ['train_vae_conv.lua','pretrain_vgg16_feat.lua','train_vgg16_tags_multilabel.lua','train_face_recognition_mimir.lua','train_medical_detector.lua','train_lumen_diffusion.lua','prepare_tokenizer_dataset.lua','train_t5.lua','train_vae_texte.lua','train_causal_lm.lua','train_gan_style.lua']:
            help_text=run('scripts/lua/training/'+name,['--help'])
            assert '--dataset-index' in help_text,(name,help_text)
        probe=work/'probe.lua';probe.write_text('''
local A=dofile(ROOTWORK..'/scripts/lua/modules/args.lua');local o=A.parse(arg)
local target=assert(o['target-script']);local calls=0
local native=Mimir.Dataset.load
Mimir.Dataset.load=function(...)
  local args={...};local ok,n=native(...);assert(ok,n);calls=calls+1
  print('SELECTION_PROBE',args[1],tostring(args[9]),tostring(args[10]),n)
  assert(args[10]=='train','wrong split')
  assert(n==tonumber(o['expected-count']),'wrong item count: '..tostring(n))
  if calls==tonumber(o['expected-calls'] or 1) then error('SELECTION_PROBE_OK',0) end
  return ok,n
end
local native_prepare=Mimir.Model.causal_lm_prepare_corpus
Mimir.Model.causal_lm_prepare_corpus=function(source,...)
  assert(source==o['dataset-index'],'causal index alias lost')
  local ok,result=native_prepare(source,...);assert(ok,result)
  print('CAUSAL_SELECTION_PROBE',source)
  error('SELECTION_PROBE_OK',0)
end
CONF=nil
dofile(ROOTWORK..'/scripts/lua/training/'..target)
''')
        scripts=['train_vae_conv.lua','pretrain_vgg16_feat.lua','train_vgg16_tags_multilabel.lua',
                 'train_face_recognition_mimir.lua','train_medical_detector.lua','train_lumen_diffusion.lua',
                 'prepare_tokenizer_dataset.lua','train_t5.lua','train_vae_texte.lua','train_causal_lm.lua','train_gan_style.lua']
        for name in scripts:
            text=name in ('train_t5.lua','train_vae_texte.lua','train_causal_lm.lua')
            common=['--target-script',name,'--expected-count','1','--dataset-index',index,
                    '--dataset-profile','text' if text else 'chosen','--no-viz','--cpu-only','--cpu',
                    '--mem-gb','1','--alloc-gb','1','--out-dir',work/name,'--out',work/(name+'-out'),
                    '--checkpoint-dir',work/(name+'-checkpoint'),'--tokenizer',tokenizer,'--base-tokenizer',tokenizer,
                    '--image-w','32','--image-h','32','--latent-w','8','--latent-h','8','--latent-c','2',
                    '--base-channels','2','--seq-len','8','--d-model','8','--layers','1','--heads','1',
                    '--mlp-hidden','16','--vocab-size','128','--config','configs/t5.json' if name=='train_t5.lua' else 'configs/causal_lm.json' if name=='train_causal_lm.lua' else 'configs/lumen_diffusion.json']
            if name=='train_lumen_diffusion.lua':common+=['--prepare-tokenizer-only','--text-conditioning','transformer','--tokenizer-bpe-merges','0']
            if name=='train_causal_lm.lua':common+=['--kv-heads','1','--latent-dim','4','--bpe-merges','0','--steps','1','--epochs','1','--tokenizer-cache','false']
            if name=='train_vae_texte.lua':common+=['--enable-context-heads','false','--enable-conditional-encoder','false','--latent-tokens','2','--proj-dim','8']
            if name=='train_gan_style.lua':common+=['--style-index',index,'--style-profile','chosen','--expected-calls','2','--size','8']
            log=run(probe,common,'SELECTION_PROBE_OK')
            if name!='train_causal_lm.lua':assert '\ttrain\t1' in log,(name,log[-3000:])
            print('PASS: native selection',name,flush=True)
            # The corresponding historical source remains loadable; no profile required.
            if name not in ('train_causal_lm.lua','train_t5.lua','train_vae_texte.lua'):
                old=[v for v in common]
                for flag in ('--dataset-index','--dataset-profile'):
                    at=old.index(flag);del old[at:at+2]
                flag='--dataset' if name=='train_lumen_diffusion.lua' else '--source-root' if name=='train_gan_style.lua' else '--dataset-root'
                old += [flag,legacy]
                run(probe,old,'SELECTION_PROBE_OK')
        # Small complete indexed runs for the other image training entry points.
        for name in ['pretrain_vgg16_feat.lua','train_vgg16_tags_multilabel.lua','train_face_recognition_mimir.lua','train_medical_detector.lua']:
            output=work/(name+'-trained')
            run('scripts/lua/training/'+name,['--dataset-index',index,'--dataset-profile','images',
                '--out-dir',output,'--epochs','1','--max-items','2','--image-w','32','--image-h','32',
                '--base-channels','4','--fc-hidden','4','--pretrain-grid','2','--log-every','1',
                '--validate-every-steps','0','--validate-every-epochs','0','--validate-holdout','false',
                '--validation-fraction','0','--autosave-every-epochs','0','--class-names','person',
                '--mem-gb','1','--alloc-gb','1','--hw','false','--cpu-only','--no-viz'])
            assert (output/'final/model/architecture.json').exists(),name
            print('PASS: actual indexed training',name,flush=True)
        gan_output=work/'gan-index-trained'
        run('scripts/lua/training/train_gan_style.lua',['--source-index',index,'--source-profile','images',
            '--style-index',index,'--style-profile','chosen','--size','8','--channels','2','--d-channels','2',
            '--epochs','1','--steps-per-epoch','1','--out-dir',gan_output,'--cpu'])
        assert (gan_output/'epoch_0001/gan_state.txt').exists()
        print('PASS: actual GAN training with independently indexed domains')
        prepared=work/'prepared-tokenizer.json';prepared.write_bytes(tokenizer.read_bytes())
        log=run('scripts/lua/training/prepare_tokenizer_dataset.lua',['--dataset-index',index,
            '--dataset-profile','text','--base-tokenizer',prepared,'--max-vocab','128','--no-viz'])
        assert 'textes=1' in log,log
        print('PASS: actual tokenizer preparation with indexed text and train-only default')
        # The causal native preparation/training path also accepts the new alias.
        causal_output=work/'causal-index-trained'
        run('scripts/lua/training/train_causal_lm.lua',['--dataset-index',index,'--dataset-profile','text',
            '--config','configs/causal_lm.json','--checkpoint-dir',causal_output,
            '--tokenizer',work/'causal-tokenizer.json','--vocab-size','128','--bpe-merges','8',
            '--seq-len','8','--d-model','8','--layers','1','--heads','1','--kv-heads','1',
            '--mlp-hidden','16','--latent-dim','4','--steps','1','--epochs','1',
            '--tokenizer-cache','false','--no-viz'])
        assert (causal_output/'final/model/architecture.json').exists()
        print('PASS: actual causal LM indexed training')
        recorder=work/'capture-args.py';capture=work/'args.json'
        recorder.write_text('#!/usr/bin/env python3\nimport sys,os,json\nopen(os.environ["ARGS_CAPTURE_PATH"],"w").write(json.dumps(sys.argv[1:]))\n')
        recorder.chmod(0o755)
        shell_env={**ENV,'MIMIR_BIN':str(recorder),'VOCAB_FILE':str(tokenizer),
                   'DATASET_INDEX':str(index),'DATASET_PROFILE':'images','ARGS_CAPTURE_PATH':str(capture)}
        shell=ROOT/'scripts/bash/training/pretrain_vgg16_feat.sh'
        subprocess.run(['bash',str(shell)],env=shell_env,cwd=ROOT,check=True,stdout=subprocess.PIPE)
        captured=json.loads(capture.read_text());assert '--dataset-index' in captured and '--dataset-root' not in captured
        subprocess.run(['bash',str(shell),'--dataset-root',str(legacy),'--dataset-profile','chosen'],env=shell_env,cwd=ROOT,check=True,stdout=subprocess.PIPE)
        captured=json.loads(capture.read_text());assert '--dataset-index' not in captured and captured[captured.index('--dataset-root')+1]==str(legacy)
        print('PASS: shell launcher environment and CLI dataset selection')
        # T5 actually trains on the selected plain text profile, not held-out text.
        config=json.loads((ROOT/'configs/t5.json').read_text())
        config['model'].update(vocab_size=128,seq_len=8,d_model=8,num_layers=1,num_heads=1,mlp_hidden=16)
        config['training'].update(steps=2,log_every=1,save_every=99,checkpoint_dir=str(work/'t5-trained'),amp=False)
        config['tokenizer'].update(path=str(work/'t5-tokenizer.json'),bpe_merges=8)
        config['dataset']={'text_path':str(train)}
        config_path=work/'t5.json';config_path.write_text(json.dumps(config))
        run('scripts/lua/training/train_t5.lua',['--config',config_path,'--dataset-index',index,'--dataset-profile','text','--no-viz'])
        assert (work/'t5-trained/final/model/architecture.json').exists()
        assert 'HELDOUT_ONLY_SENTINEL' not in (work/'t5-tokenizer.json').read_text()
        print('PASS: actual T5 indexed text training and held-out vocabulary isolation')


if __name__=='__main__':main()
