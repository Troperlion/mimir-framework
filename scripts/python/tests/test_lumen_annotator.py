#!/usr/bin/env python3
"""Exercise Annotator sidecars, raster masks and reserved splits through native Lumen training."""
import hashlib
import json
import os
import re
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME="cpu", MIMIR_RUNTIME_AUTOTUNE="0")


def run(script, *args):
    p = subprocess.run([str(ROOT / "run_mimir.sh"), "--lua", str(script), "--", *map(str, args)],
                       cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    output = p.stdout.decode(errors="replace")
    assert p.returncode == 0, output[-10000:]
    return output


def png(path, width, height, channels, raw):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + raw[y*width*channels:(y+1)*width*channels] for y in range(height))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB",width,height,8,2 if channels==3 else 0,0,0,0)) +
                     chunk(b"IDAT",zlib.compress(rows)) + chunk(b"IEND",b""))


with tempfile.TemporaryDirectory(prefix="lumen-annotator-") as temporary:
    root = Path(temporary)
    run(ROOT / "scripts/lua/tests/test_lumen_causal.lua", "--out", root)
    data = root / "data"
    data.mkdir()
    polygon = {"type":"polygon","points":[[0,0],[1,0],[0,1]]}
    annotation = {"image":"train.png", "captions":{"primary":"", "alternatives":["a blue sky","a green tree captionalternativeonly"]},
        "identity":{"name":"Asha","work":"chapter one"},
        "character":{"species":"human","locomotion_category":"biped","anatomy":"two arms"},
        "entities":[{"id":"person","phrase":"person","role":"primary_subject","mask":polygon,
            "track":{"id":"asha-1","name":"Asha tracktrainingonly"},
            "skeleton":{"name":"human","points":[
                {"name":"hip","position":[.5,.5]},
                {"name":"foot","position":[.5,.9],"parent":"hip","role":"support","marker":"foot",
                 "stance":"plantigrade","direction":{"from":[.4,.9],"to":[.6,.9]},"entities":["text"]}],
                "edges":[{"from":"hip","to":"foot","label":"leg"}]}},
            {"id":"text","phrase":"sign","role":"text","mask":polygon,
             "ocr":{"text":"こんにちは","translation":"Bonjour","source_language":"ja","target_language":"fr","tags":["dialogue"]}}],
        "attributes":[{"entity":"person","property":"color","value":"blue"}],
        "relations":[{"subject":"person","predicate":"holds","object":"text"}],
        "lighting":{"description":"soft","source":"left","target":"person"},
        "composition":{"description":"centered"},
        "quality":{"caption_verified":True,"relations_verified":False}}
    splits = {}
    def entry(path):
        raw=path.read_bytes()
        return {"path":path.name,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
    for name in ("train","validation","test"):
        image=data / (name+".png")
        png(image,4,4,3,bytes((i*37)%256 for i in range(48)))
        sidecar=json.loads(json.dumps(annotation));sidecar["image"]=image.name
        if name!="train": sidecar["identity"]["name"]=name+"reservedonly"
        path=data / (name+".json");path.write_text(json.dumps(sidecar))
        mask=data / (name+"_mask.png");png(mask,4,4,1,bytes([255]+[0]*15))
        splits[name]=[{**entry(image),"annotation":{**entry(path),"format":"mimir_annotation"},"mask":entry(mask)}]
    # Keep an image with neither a text sidecar nor structured annotations.
    bare=data / "unannotated.png"
    png(bare,4,4,3,bytes((i*19)%256 for i in range(48)))
    splits["train"].append(entry(bare))
    bare_validation=data / "validation_unannotated.png"
    bare_validation.write_bytes(bare.read_bytes())
    splits["validation"].insert(0,entry(bare_validation))
    (data / "dataset.index.json").write_text(json.dumps({"schema":"mimir.dataset_index","version":1,
        "producer":"mimir.annotator","default_profile":"annotations",
        "profiles":{"annotations":{"format":"annotated_images_v1","splits":splits}}}))
    fixture=root / "fixture.lua"
    fixture.write_text('''
local A=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local opts=A.parse(arg)
local cfg=assert(Mimir.Architectures.default_config("vae_conv"))
for k,v in pairs({image_w=4,image_h=4,image_c=3,latent_w=4,latent_h=4,latent_c=3,
 base_channels=4,resnet=false,attention=false,enc_norm="none",dec_norm="none",
 use_skip_connections=false,use_encoder_prior=false,text_cond=false}) do cfg[k]=v end
assert(Mimir.Model.create("vae_conv",cfg));assert(Mimir.Model.allocate_params());assert(Mimir.Model.init_weights("xavier",42))
assert(Mimir.Serialization.save(opts.out,"raw_folder",{save_optimizer=false,save_tokenizer=false,save_encoder=false}))
local annotation=assert(read_json(opts.annotation))
local context=assert(Mimir.Model.conditioning_prompt("",annotation))
for _,text in ipairs({"identity name Asha","character anatomy two arms","points [[", "tracked_identity asha-1", "こんにちは", "Bonjour", "attribute person color blue", "relation person holds text", "heel_to_toes", "stance plantigrade", "lighting source left", "composition description centered"}) do
 assert(context:find(text,1,true),text)
end
assert(not context:find("caption_verified",1,true))
print("ANNOTATOR_CONTEXT_OK")
''')
    assert "ANNOTATOR_CONTEXT_OK" in run(fixture,"--out",root / "vae","--annotation",data / "train.json")
    config={"lumen_diffusion":{"image_w":4,"image_h":4,"image_c":3,"latent_w":4,"latent_h":4,"latent_c":3,
        "patch_size":2,"hidden_size":8,"depth":1,"num_heads":2,"diffusion_steps":4,
        "vae_checkpoint":str(root / "vae"),"text_causal_checkpoint":str(root / "causal"),"dynamic_text_seq_len":True},
        "training":{"validation_items":1,"validation_every_steps":1,"validation_feedback_enabled":False,
                    "validation_sample_steps":2,"validation_guidance":1.25,
                    "vae_calibration_items":1,"cfg_dropout":0,"epochs":1}}
    # An Annotator sidecar may identify only the work, without naming a character.
    work_data=root / "work-only";work_data.mkdir()
    (work_data / "scene.png").write_bytes((data / "train.png").read_bytes())
    work_annotation=json.loads(json.dumps(annotation));work_annotation["image"]="scene.png"
    work_annotation["identity"]={"name":"","work":"Only the work is known"}
    (work_data / "scene.json").write_text(json.dumps(work_annotation))
    work_fixture=root / "work-only.lua"
    work_fixture.write_text('''local A=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local opts=A.parse(arg)
assert(Mimir.Dataset.load(opts.dataset,4,4,2,false,nil,64,true))
local item=assert(Mimir.Dataset.get(1,false))
assert(item.annotation.identity.name=="" and item.annotation.identity.work=="Only the work is known")
local prompt=assert(Mimir.Model.conditioning_prompt(item.text,item.annotation))
assert(prompt:find("identity work Only the work is known",1,true))
print("ANNOTATOR_WORK_ONLY_NATIVE_OK")
''')
    assert "ANNOTATOR_WORK_ONLY_NATIVE_OK" in run(work_fixture,"--dataset",work_data)
    (root / "config.json").write_text(json.dumps(config))
    common=["--logf-every",1,"--config",root / "config.json","--dataset-index",data / "dataset.index.json","--out",root / "lumen"]
    output=run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common)
    assert "validation=index" in output or "source validation=index.validation" in output
    assert "masque=16 pixels" in output, output[-3000:]
    saved=json.loads((root / "lumen/final/model/architecture.json").read_text())["model_config"]
    assert saved["lumen_validation_conditioning"]=="annotations_to_image"
    assert saved["validation_sample_steps"]==2 and saved["validation_guidance"]==1.25
    assert "conditioning=annotations_to_image" in output
    loop=saved["training_state"]
    assert loop["training_count"]==2 and loop["validation_count"]==1 and loop["validation_source"]=="index.validation"
    assert loop["global_step"]==2,loop
    assert loop["validation_indices"]==[2],loop # Skip the unannotated first validation item.
    assert loop["annotation_audit"]["items"]==2,loop
    audit=loop["annotation_audit"]
    for key,value in {"annotated":1,"empty_primary":1,"alternative_captions":2,"entities":2,"polygons":2,
                      "skeletons":1,"ocr_regions":1,"captions_verified":1,"relations_verified":0,"raster_masks":1}.items():
        assert audit.get(key,0)==value,(key,audit)
    # Force a plateau threshold so native training must apply the LR penalty.
    feedback_output=run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,
        "--out",root / "feedback","--epochs",2,"--warmup-steps",0,
        "--validation-feedback","--validation-penalty-patience",1,
        "--validation-improve-threshold",10,"--validation-max-penalties",0)
    assert "feedback=PENALTY" in feedback_output
    rates=[float(x) for x in re.findall(r"\blr=([0-9.eE+-]+)",feedback_output)]
    assert len(rates)==4 and min(rates)<rates[0],rates
    feedback_saved=json.loads((root / "feedback/final/model/architecture.json").read_text())["model_config"]["training_state"]
    assert feedback_saved["validation_penalties"]==3 and feedback_saved["validation_lr_scale"]<1
    assert feedback_saved["validation_feedback_step"]==4
    print("LUMEN_VALIDATION_LR_FEEDBACK_OK native plateau penalties change subsequent training LR")
    validation_fixture=root / "mask_effect.lua"
    validation_fixture.write_text('''
local A=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local opts=A.parse(arg)
local architecture=assert(read_json(opts.checkpoint.."/model/architecture.json"))
architecture.model_config.dtype="float32"
assert(Mimir.Model.create("lumen_diffusion",architecture.model_config))
assert(Mimir.Model.allocate_params())
assert(Mimir.Serialization.load(opts.checkpoint,"raw_folder",{load_optimizer=false,load_encoder=false}))
local image={};for i=0,47 do image[i+1]=(i*37)%256 end
local mask={};for i=1,16 do mask[i]=i==1 and 255 or 0 end
local annotation=assert(read_json(opts.annotation))
local normal=assert(Mimir.Model.lumen_validate_step(image,"",42,{annotation=annotation}))
local masked=assert(Mimir.Model.lumen_validate_step(image,"",42,{annotation=annotation,mask=mask}))
assert(masked.mask_pixels==16 and masked.context_tokens>77)
assert(masked.has_text_description and masked.text_reconstruction_mae>=0)
local textonly=assert(Mimir.Model.lumen_train_step(image,"a blue sky",42,1e-5,"adamw",
 {annotation=annotation,mask=mask,text_only=true}))
assert(textonly.text_only_conditioning and textonly.context_tokens<masked.context_tokens)
assert(textonly.bbox_count==2 and textonly.mask_pixels==16)
assert(masked.bbox_count==2 and masked.relation_count==1 and masked.skeleton_region_count>0)
assert(math.abs(masked.loss-normal.loss)>1e-8,"mask has no effect on objective")
local invalid,err=Mimir.Model.lumen_validate_step(image,"",42,{mask={255}})
assert(not invalid and err:find("mask must",1,true),tostring(err))
print("LUMEN_ANNOTATOR_MASK_EFFECT_OK")
''')
    assert "LUMEN_ANNOTATOR_MASK_EFFECT_OK" in run(validation_fixture,"--checkpoint",root / "lumen/final","--annotation",data / "train.json")
    # Each policy switch changes the actual native context/supervision, while
    # keeping decoded images, partial examples and source annotations intact.
    policy_fixture=root / "policy_effect.lua"
    policy_fixture.write_text('''
local Args=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local A=dofile(ROOTWORK.."/scripts/lua/modules/lumen_annotations.lua")
local opts=Args.parse(arg)
local saved=assert(read_json(opts.checkpoint.."/model/architecture.json"))
saved.model_config.dtype="float32"
assert(Mimir.Model.create("lumen_diffusion",saved.model_config))
assert(Mimir.Model.allocate_params())
assert(Mimir.Serialization.load(opts.checkpoint,"raw_folder",{load_optimizer=false,load_encoder=false}))
assert(Mimir.Dataset.load(opts.dataset,4,4,1,false,nil,64,true))
local source=assert(Mimir.Dataset.get(1))
for _,feature in ipairs({"relations","masks","skeletons","tracks"}) do
 local selected=A.apply(source,A.policy(nil,{[feature]=false}))
 local prompt=assert(Mimir.Model.conditioning_prompt(selected.text,selected.annotation))
 local stats=assert(Mimir.Model.lumen_validate_step(selected.image,selected.text,42,{annotation=selected.annotation,mask=selected.mask}))
 if feature=="relations" then assert(stats.relation_count==0 and not prompt:find("relation person holds",1,true)) end
 if feature=="masks" then assert(stats.mask_pixels==0 and stats.bbox_count==2 and not prompt:find("mask polygon",1,true)) end
 if feature=="skeletons" then assert(stats.skeleton_region_count==0 and not prompt:find("skeleton",1,true)) end
 if feature=="tracks" then assert(not prompt:find("tracked_identity",1,true) and not prompt:find("tracktrainingonly",1,true)) end
 assert(source.annotation.entities[1].mask and source.annotation.entities[1].skeleton and source.annotation.entities[1].track)
end
assert(Mimir.Dataset.release(1))
print("LUMEN_ANNOTATION_POLICY_NATIVE_OK")
''')
    assert "LUMEN_ANNOTATION_POLICY_NATIVE_OK" in run(policy_fixture,"--checkpoint",root / "lumen/final",
        "--dataset",data / "dataset.index.json")
    policy={"enabled":True,"relations":False,"masks":False,"skeletons":False,"tracks":False}
    policy_config=json.loads(json.dumps(config))
    policy_config["training"]["annotations"]=policy
    policy_path=root / "policy-config.json";policy_path.write_text(json.dumps(policy_config))
    policy_common=["--logf-every",1,"--config",policy_path,"--dataset-index",data / "dataset.index.json",
                   "--out",root / "policy","--htop","--no-csv"]
    output=run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*policy_common)
    assert "masque=16 pixels" not in output
    state=json.loads((root / "policy/final/model/architecture.json").read_text())["model_config"]
    assert state["annotation_training"]==policy and state["training_state"]["annotation_policy"]==policy
    effective=state["training_state"]["effective_annotation_audit"]
    assert state["training_state"]["global_step"]==2 and effective["items"]==2
    assert all(effective.get(k,0)==0 for k in ("relations","polygons","raster_masks","skeletons","tracked_occurrences")),effective
    assert all(state["lumen_last_validation_metrics"][k]==0 for k in
        ("last_validation_relation_count","last_validation_mask_pixels","last_validation_skeleton_region_count"))
    bare_manifest=json.loads((data / "dataset.index.json").read_text())
    bare_manifest["profiles"]["annotations"]["splits"]["validation"]=[entry(bare_validation)]
    bare_index=data / "bare-validation.index.json";bare_index.write_text(json.dumps(bare_manifest))
    run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*policy_common,"--dataset-index",bare_index,"--out",root / "no-validation")
    none=json.loads((root / "no-validation/final/model/architecture.json").read_text())["model_config"]
    assert none["training_state"]["validation_count"]==0 and none["training_state"]["global_step"]==2
    assert "lumen_last_validation_metrics" not in none
    # Resume restores the saved policy even if the supplied JSON has defaults.
    run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,"--resume",root / "policy/final","--out",root / "policy-resumed")
    resumed=json.loads((root / "policy-resumed/final/model/architecture.json").read_text())["model_config"]
    assert resumed["annotation_training"]==policy
    rejected=subprocess.run([str(ROOT / "run_mimir.sh"),"--lua",str(ROOT / "scripts/lua/training/train_lumen_diffusion.lua"),"--",
        *map(str,policy_common),"--resume",str(root / "policy/final"),"--annotation-masks","true"],cwd=ROOT,env=ENV,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30)
    assert rejected.returncode!=0 and "options d'annotations" in rejected.stdout.decode(errors="replace")
    output=run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,"--out",root / "no-annotations","--no-annotations")
    off=json.loads((root / "no-annotations/final/model/architecture.json").read_text())["model_config"]
    assert off["annotation_training"]["enabled"] is False and off["training_state"]["global_step"]==2
    assert off["training_state"]["effective_annotation_audit"].get("annotated",0)==0
    assert "bbox=0 zones_squelette=0 relations=0" in output and "masque=16 pixels" not in output
    output=run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,"--resume",root / "lumen/final")
    assert "reprise:" in output
    # Selection is based on source annotations, independently of supervision toggles.
    for kind,source_index in [("annoted",1),("no-annoted",2)]:
        selected=root / ("items-"+kind)
        output=run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,
            "--item-type",kind,"--out",selected,"--htop","--no-csv")
        typed=json.loads((selected / "final/model/architecture.json").read_text())["model_config"]
        loop=typed["training_state"]
        assert typed["training_item_type"]==kind and loop["item_type"]==kind
        assert loop["training_count"]==1 and loop["global_step"]==1 and loop["order"]==[source_index],loop
        assert loop["validation_count"]==1 and loop["validation_indices"]==[2],loop
        assert "last_validation_diffusion_loss" in typed["lumen_last_validation_metrics"]
    run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,
        "--resume",root / "items-no-annoted/final","--out",root / "items-resumed")
    resumed=json.loads((root / "items-resumed/final/model/architecture.json").read_text())["model_config"]
    assert resumed["training_item_type"]=="no-annoted" and resumed["training_state"]["training_count"]==1
    run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,"--item-type","annoted",
        "--no-annotations","--out",root / "annoted-without-supervision")
    independent=json.loads((root / "annoted-without-supervision/final/model/architecture.json").read_text())["model_config"]
    assert independent["training_state"]["order"]==[1] and independent["annotation_training"]["enabled"] is False
    for extra,expected in [(["--item-type","invalid"],"--item-type"),
                           (["--resume",root / "items-no-annoted/final","--item-type","annoted"],"reprise incompatible")]:
        rejected=subprocess.run([str(ROOT / "run_mimir.sh"),"--lua",str(ROOT / "scripts/lua/training/train_lumen_diffusion.lua"),"--",
            *map(str,[*common,*extra])],cwd=ROOT,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30)
        assert rejected.returncode!=0 and expected in rejected.stdout.decode(errors="replace")
    # Decoder geometry is resolved before dataset loading, including conflicting CLI dimensions.
    output=run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,
        "--image-w",0,"--image-h",0,"--out",root / "decoder-sized")
    assert "sortie décodeur VAE prioritaire: 4x4x3" in output
    sized=json.loads((root / "decoder-sized/final/model/architecture.json").read_text())["model_config"]
    assert (sized["image_w"],sized["image_h"],sized["output_dim"])==(4,4,48)
    generated=root / "decoder-sized.ppm"
    run(ROOT / "scripts/lua/inferences/lumen_text2img_generate.lua","--checkpoint",root / "decoder-sized/final",
        "--prompt","sky","--steps",1,"--guidance",1,"--out",generated,"--no-viz")
    assert generated.read_bytes().startswith(b"P6\n4 4\n255\n")
    # Native generation also inherits a rectangular decoder's dimensions.
    rect_fixture=root / "rectangular-decoder.lua"
    rect_fixture.write_text('''local A=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local opts=A.parse(arg)
local v=assert(Mimir.Architectures.default_config("vae_conv"))
for k,x in pairs({image_w=8,image_h=4,image_c=3,latent_w=4,latent_h=2,latent_c=3,
 base_channels=4,resnet=false,attention=false,enc_norm="none",dec_norm="none",stochastic_latent=false,
 use_skip_connections=false,use_encoder_prior=false,text_cond=false}) do v[k]=x end
assert(Mimir.Model.create("vae_conv",v));assert(Mimir.Model.allocate_params());assert(Mimir.Model.init_weights("xavier",42))
assert(Mimir.Serialization.save(opts.out,"raw_folder",{save_optimizer=false,save_tokenizer=false,save_encoder=false}))
assert(Mimir.Tokenizer.load(opts.causal.."/tokenizer/tokenizer.json"))
local cfg={image_w=16,image_h=16,image_c=3,latent_w=8,latent_h=8,latent_c=4,
 hidden_size=8,depth=1,mlp_ratio=2,num_heads=2,patch_size=4,diffusion_steps=4,
 text_causal_checkpoint=opts.causal,vae_checkpoint=opts.out,vae_scale=1,reflection=false,
 vocab_size=Mimir.Tokenizer.vocab_size()}
assert(Mimir.Model.create("lumen_diffusion",cfg));assert(Mimir.Model.allocate_params());assert(Mimir.Model.init_weights("xavier",43))
local effective=assert(Mimir.Model.get_config())
assert(effective.image_w==8 and effective.image_h==4 and effective.output_dim==96)
local image,w,h,c=Mimir.Model.lumen_text2img("sky",42,1,1)
assert(image and w==8 and h==4 and c==3 and #image==96)
print("LUMEN_DECODER_GEOMETRY_OK")
''')
    assert "LUMEN_DECODER_GEOMETRY_OK" in run(rect_fixture,"--out",root / "rect-vae","--causal",root / "causal")
    # The same inclusion rule applies to legacy directories, including a warm cache.
    (work_data / "unannotated.png").write_bytes(bare.read_bytes())
    for attempt in range(2):
        run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua","--config",root / "config.json",
            "--dataset",work_data,"--validation-items",0,"--out",root / ("plain-"+str(attempt)))
        plain=json.loads((root / ("plain-"+str(attempt)) / "final/model/architecture.json").read_text())["model_config"]["training_state"]
        assert plain["training_count"]==2 and plain["global_step"]==2,plain
        assert plain["annotation_audit"]["annotated"]==1,plain
    # Fresh Transformer hydration must include every training alternative and
    # structured field, without learning words from the reserved splits.
    base=root / "transformer-base-tokenizer.json"
    base.write_bytes((root / "causal/tokenizer/tokenizer.json").read_bytes())
    run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua", "--config",root / "config.json",
        "--dataset-index",data / "dataset.index.json","--out",root / "transformer",
        "--text-conditioning","transformer","--tokenizer",base,"--tokenizer-bpe-merges",0)
    vocabulary=json.loads((root / "transformer/final/tokenizer/tokenizer.json").read_text())["vocab"]
    assert "captionalternativeonly" in vocabulary
    assert "tracktrainingonly" in vocabulary
    assert "validationreservedonly" not in vocabulary and "testreservedonly" not in vocabulary
    base_off=root / "transformer-disabled-base.json"
    base_off.write_bytes((root / "causal/tokenizer/tokenizer.json").read_bytes())
    run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua", "--config",root / "config.json",
        "--dataset-index",data / "dataset.index.json","--out",root / "transformer-no-tracks",
        "--text-conditioning","transformer","--tokenizer",base_off,"--tokenizer-bpe-merges",0,"--no-annotation-tracks")
    disabled_vocab=json.loads((root / "transformer-no-tracks/final/tokenizer/tokenizer.json").read_text())["vocab"]
    assert "tracktrainingonly" not in disabled_vocab and "captionalternativeonly" in disabled_vocab
    # A holdout can reserve a non-terminal annotated item. The unannotated image
    # stays in train, and neither its index nor tokenizer preparation leaks validation.
    holdout=root / "annotated-holdout";holdout.mkdir()
    (holdout / "a_annotated.png").write_bytes((data / "train.png").read_bytes())
    held_annotation=json.loads(json.dumps(annotation));held_annotation["image"]="a_annotated.png"
    held_annotation["identity"]["name"]="heldoutreservedonly"
    (holdout / "a_annotated.json").write_text(json.dumps(held_annotation))
    (holdout / "z_bare.png").write_bytes(bare.read_bytes())
    held_base=root / "holdout-base.json";held_base.write_bytes((root / "causal/tokenizer/tokenizer.json").read_bytes())
    run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua","--config",root / "config.json","--dataset",holdout,
        "--out",root / "holdout-output","--text-conditioning","transformer","--tokenizer",held_base,
        "--tokenizer-bpe-merges",0,"--htop","--no-csv")
    held=json.loads((root / "holdout-output/final/model/architecture.json").read_text())["model_config"]
    assert held["training_state"]["training_count"]==1 and held["training_state"]["validation_count"]==1
    assert held["training_state"]["annotation_audit"].get("annotated",0)==0
    assert held["training_state"]["order"][0]!=held["training_state"]["validation_indices"][0]
    held_vocab=json.loads((root / "holdout-output/final/tokenizer/tokenizer.json").read_text())["vocab"]
    assert "heldoutreservedonly" not in held_vocab

    # The configuration default and explicit CLI override use the same selection.
    typed_config=json.loads(json.dumps(config));typed_config["training"]["item_type"]="no-annoted"
    typed_path=root / "item-type-config.json";typed_path.write_text(json.dumps(typed_config))
    for extra,expected in [([],1),(["--item-type","all"],2)]:
        destination=root / ("item-config-"+str(expected))
        run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua",*common,"--config",typed_path,"--out",destination,*extra)
        state=json.loads((destination / "final/model/architecture.json").read_text())["model_config"]["training_state"]
        assert state["training_count"]==expected and state["global_step"]==expected
    only_bare=root / "only-bare";only_bare.mkdir();(only_bare / "bare.png").write_bytes(bare.read_bytes())
    rejected=subprocess.run([str(ROOT / "run_mimir.sh"),"--lua",str(ROOT / "scripts/lua/training/train_lumen_diffusion.lua"),"--",
        *map(str,["--config",root / "config.json","--dataset",only_bare,"--item-type","annoted","--out",root / "empty-selection"])],
        cwd=ROOT,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30)
    assert rejected.returncode!=0 and "compatible avec --item-type=annoted" in rejected.stdout.decode(errors="replace")
    for kind,expected_validation in [("annoted",0),("no-annoted",1)]:
        destination=root / ("holdout-"+kind)
        run(ROOT / "scripts/lua/training/train_lumen_diffusion.lua","--config",root / "config.json", "--dataset",holdout,
            "--validation-items",1,"--validation-holdout","true","--item-type",kind,"--out",destination,"--htop","--no-csv")
        state=json.loads((destination / "final/model/architecture.json").read_text())["model_config"]["training_state"]
        assert state["training_count"]==1 and state["validation_count"]==expected_validation

print("LUMEN_ANNOTATOR_OK")
