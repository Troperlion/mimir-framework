#!/usr/bin/env python3
"""Real native training, validation, checkpoint and generation for each template."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[3]
ENV=dict(os.environ,OMP_NUM_THREADS='1',MIMIR_DISABLE_VULKAN='1',MIMIR_DISABLE_OPENCL='1',
         MIMIR_DISABLE_CUDA='1',MIMIR_DISABLE_ROCM='1',MIMIR_RUNTIME_AUTOTUNE='0')


def run(args,success=True):
    result=subprocess.run([str(ROOT/'run_mimir.sh'),*args],cwd=ROOT,env=ENV,text=True,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
    assert (result.returncode==0)==success,result.stdout
    return result.stdout


def check(work):
    templates={
        'thinking':dict(name='thinking',mode='reflection',tokens=['<thincking>','</thincking>'],roles=dict(reflect='<thincking>',final='</thincking>')),
        'plain':dict(name='plain',tokens=[]),
        'dialogue':dict(name='dialogue',tokens=['<SYSTEM>','<USER>','<CONTEXT>','</CONTEXT>','<REFLECT>','<ASSISTANT>','<FINAL>']),
        'reflection':dict(name='reflection',tokens=['<REFLECT>','<FINAL>']),
        'custom':dict(name='custom',mode='reflection',tokens=['<THINK>','<ANSWER>'],roles=dict(reflect='<THINK>',final='<ANSWER>')),
        'dialogue-post':dict(name='dialogue-post',mode='dialogue',tokens=['<SYSTEM>','<USER>','<ASSISTANT>','<REFLECT>','<FINAL>']),
    }
    contents={
        'thinking':'alpha beta\n<thincking>beta alpha\n</thincking>gamma delta\n\n',
        'plain':'alpha beta gamma delta alphabet abcdefghijklmnopqrstuvwxyz\n',
        'dialogue':'<SYSTEM>alpha beta\n<USER>alpha beta\n<ASSISTANT>gamma delta\n\n',
        'reflection':'alpha beta\n<REFLECT>beta alpha\n<FINAL>gamma delta\n\n',
        'custom':'alpha beta\n<THINK>beta alpha\n<ANSWER>gamma delta\n\n',
        'dialogue-post':'<SYSTEM>alpha beta\n<USER>alpha beta\n<ASSISTANT><REFLECT>beta alpha\n<FINAL>gamma delta\n\n',
    }
    profiles={}
    for name,text in contents.items():
        splits={}
        for split in ['train','validation','test']:
            path=work/f'{name}-{split}.txt'
            path.write_text(text*(16 if split=='train' else 2))
            splits[split]=[dict(path=path.name,bytes=path.stat().st_size,
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest())]
        profiles[name]=dict(format='plain_utf8' if name=='plain' else 'causal_dialogue_v1',
                            control_template=name,splits=splits)
    index=work/'dataset.index.json'
    document=dict(schema='mimir.dataset_index',version=1,default_profile='plain',
                  control_templates=templates,profiles=profiles)
    index.write_text(json.dumps(document))
    def train(name,success=True,out=None,source=None):
        args=['--lua','scripts/lua/training/train_causal_lm.lua','--','--corpus',str(index),
                    '--dataset-profile',name,'--checkpoint-dir',str(out or work/name),
                    '--tokenizer',str(work/f'{name}-tokenizer.json'),'--steps','1',
                    '--seq-len','8','--d-model','8','--layers','1','--heads','2','--kv-heads','1',
                    '--mlp-hidden','16','--latent-dim','4','--vocab-size','256','--bpe-merges','20',
                    '--dataset-block-bytes','1024','--save-every','0','--no-viz','--tokenizer-threads','3','--bpe-threads','2',
                    '--override','training.validate_items=2','--override','training.validate_every_steps=1',
                    '--validation-preview-items','1','--validation-preview-tokens','6','--no-validation-generate-preview']
        if source: args+=['--resume-from',str(source)]
        return run(args,success)
    for name in templates:
        preparation_log=train(name)
        study_markers = [preparation_log.find(marker) for marker in ('[BPE] Étude démarrée', '[BPE disque]')]
        study_start = min(position for position in study_markers if position >= 0)
        assert preparation_log.index('découverte complète vérifiée') < study_start, preparation_log
        checkpoint=work/name/'final'
        config=json.loads((checkpoint/'model/architecture.json').read_text())['model_config']
        assert config['tokenizer_bpe_threads']==2
        assert config['tokenizer_scan_threads']==3
        assert config['validation_preview_items']==1 and config['validation_preview_tokens']==6
        assert config['validation_generate_preview'] is False
        actual=config['control_template']
        assert actual['name']==name and actual['tokens']==templates[name]['tokens']
        assert config['validation_source']=='dataset_index' and config['validation_samples']>0
        tokenizer=json.loads((checkpoint/'tokenizer/tokenizer.json').read_text())
        for token in templates[name]['tokens']: assert token in tokenizer['vocab']
        script=work/f'infer-{name}.lua'
        script.write_text('''
local checkpoint = CHECKPOINT
local cfg = assert(read_json(checkpoint .. "/model/architecture.json")).model_config
cfg.dtype="float32" -- Match the fixture; serialized F32 is normalized by the production CLI.
assert(Mimir.Tokenizer.load(checkpoint .. "/tokenizer/tokenizer.json"))
assert(Mimir.Model.create("causal_lm", cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Serialization.load(checkpoint, "raw_folder", {
  load_optimizer=false, load_tokenizer=false, load_encoder=false,
  apply_model_config=false, load_layer_metadata=false, strict_mode=true,
}))
local options = { max_new_tokens=8, temperature=0.8, top_k=0, top_p=1,
  seed=42, system_prompt="alpha beta", trace_tokens=true, use_memory=false, max_thinking_tokens=0 }
for _, chat in ipairs({false,true}) do
  local response, err, trace
  if chat then response,err,trace=Mimir.Model.causal_lm_chat("alpha beta","",options)
  else response,err,trace=Mimir.Model.causal_lm_generate("alpha beta",options) end
  assert(response~=nil,tostring(err))
  local prompt=Mimir.Tokenizer.detokenize(trace.prompt)
  if cfg.control_template.mode=="plain" then
    local raw=Mimir.Tokenizer.tokenize("alpha beta")
    assert(#trace.prompt==#raw-1,"plain template added prompt markers")
    for i,id in ipairs(trace.prompt) do assert(id==raw[i]) end
  elseif cfg.control_template.mode=="dialogue" then
    assert(prompt:find("<SYSTEM>",1,true) and prompt:find("<USER>",1,true))
    if cfg.control_template.name=="dialogue-post" then
      assert(not prompt:find("<REFLECT>",1,true),"reflection belongs after assistant in this template")
    else
      local reflect=assert(prompt:find("<REFLECT>",1,true))
      assert(not prompt:find("<ASSISTANT>",1,true),"thinking should start before assistant")
    end
  else
    assert(prompt:find(cfg.control_template.roles.reflect,1,true))
    assert(not prompt:find("<SYSTEM>",1,true) and not prompt:find("<USER>",1,true) and not prompt:find("<ASSISTANT>",1,true))
  end
  assert(not prompt:find("Repères",1,true))
  local phase=cfg.control_template.mode=="reflection" and "reflect" or cfg.control_template.mode=="plain" and "plain" or "assistant"
  if cfg.control_template.name=="dialogue" then phase="reflect" end
  assert(trace.steps[1].control_phase==phase)
  if phase=="reflect" then assert(trace.steps[1].forced_control,"zero thinking budget must force a forward boundary") end
  for _,step in ipairs(trace.steps) do
    local marker=Mimir.Tokenizer.detokenize({step.selected_token_id})
    assert(marker~="<SYSTEM>" and marker~="<USER>" and marker~="<CONTEXT>" and marker~="<PAD>" and marker~="<BOS>")
    if step.control_phase=="final" then
      assert(marker~=cfg.control_template.roles.reflect and marker~=cfg.control_template.roles.final)
    end
  end
end
if cfg.control_template.name=="dialogue" then
  options.thinking=false
  local response,err,trace=Mimir.Model.causal_lm_generate("alpha beta",options)
  assert(response~=nil,tostring(err))
  assert(trace.steps[1].control_phase=="assistant")
end
options.raw_prompt=true
local response,err,trace=Mimir.Model.causal_lm_generate("alpha beta",options)
assert(response~=nil,tostring(err))
local raw=Mimir.Tokenizer.tokenize("alpha beta")
assert(#trace.prompt==#raw-1 and trace.steps[1].control_phase=="unrestricted")
for i,id in ipairs(trace.prompt) do assert(id==raw[i]) end
print("NATIVE_CONTROL_TEMPLATE_GENERATION_OK " .. cfg.control_template.name)
'''.replace('CHECKPOINT',json.dumps(str(checkpoint))))
        assert 'NATIVE_CONTROL_TEMPLATE_GENERATION_OK' in run(['--lua',str(script)])
    cli=['--lua','scripts/lua/inferences/causal_lm_generate.lua','--',
         '--checkpoint',str(work/'thinking/final'),'--prompt','alpha beta',
         '--no-system-prompt','--no-memory','--no-viz','--max-new-tokens','4',
         '--max-thinking-tokens','0','--temperature','0']
    output=run(cli)
    assert '[DEBUG] forced_control=true' in output and '[DEBUG] prompt_length=' in output
    assert 'template=thinking mode=reflection' in output
    raw_output=run(cli+['--raw-prompt'])
    assert 'prompt brut / contrôle libre' in raw_output and 'control_phase=unrestricted' in raw_output
    assert '[DEBUG] forced_control=true' not in raw_output
    phase=work/'phase-dialogue'
    train('dialogue',out=phase,source=work/'plain/final')
    phase_config=json.loads((phase/'final/model/architecture.json').read_text())['model_config']
    assert phase_config['control_template']['mode']=='dialogue'
    old=json.loads((work/'plain/final/tokenizer/tokenizer.json').read_text())
    new=json.loads((phase/'final/tokenizer/tokenizer.json').read_text())
    assert all(new['vocab'][token]==token_id for token,token_id in old['vocab'].items())
    assert new['bpe_merges']==old['bpe_merges']
    assert all(token in new['vocab'] for token in templates['dialogue']['tokens'])
    profiles['plain']['control_template']='missing'
    index.write_text(json.dumps(document))
    assert 'Unknown dataset control_template reference' in train('plain',False)
    profiles['plain']['control_template']='reflection'
    index.write_text(json.dumps(document))
    assert 'incompatible with its corpus format' in train('plain',False)
    print('CAUSAL_CONTROL_TEMPLATES_NATIVE_OK plain/dialogue/reflection/custom, validation, checkpoints, generation/chat, raw bypass, invalid declarations')


if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='mimir-control-templates-') as directory:
        check(Path(directory))
