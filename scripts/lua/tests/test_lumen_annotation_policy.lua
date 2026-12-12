local A=dofile((ROOTWORK or ".").."/scripts/lua/modules/lumen_annotations.lua")
local source={image={1,2,3},text="primary caption",mask={255},mask_file="mask.png",
  annotation={captions={primary="primary caption",alternatives={"alternative"}},
    entities={{id="person",phrase="person",bbox={0,0,1,1},mask={type="polygon",points={{0,0},{1,0},{0,1}}},
      skeleton={name="human",points={{name="hip",position={0.5,0.5}}}},track={id="person-1",name="person"}}},
    relations={{subject="person",predicate="above",object="person"}}}}
assert(A.apply(source,A.policy())==source)
for _,feature in ipairs({"relations","masks","skeletons","tracks"}) do
  local policy=A.policy(nil,{[feature]=false})
  local result=A.apply(source,policy)
  assert(result.image==source.image and result.text==source.text)
  assert(result.annotation~=source.annotation)
  assert((result.annotation.relations==nil)==(feature=="relations"))
  local entity=result.annotation.entities[1]
  assert((entity.mask==nil)==(feature=="masks"))
  assert((result.mask==nil)==(feature=="masks"))
  assert((entity.skeleton==nil)==(feature=="skeletons"))
  assert((entity.track==nil)==(feature=="tracks"))
  assert(entity.bbox==source.annotation.entities[1].bbox)
  assert(source.annotation.entities[1].mask and source.annotation.entities[1].skeleton and source.annotation.entities[1].track)
end
local off=A.apply(source,A.policy({annotations=false}))
assert(off.annotation==nil and off.mask==nil and off.mask_file==nil)
assert(off.text==source.text and off.image==source.image)
local empty={image={},text=""}
local unchanged=A.apply(empty,A.policy(nil,false))
assert(unchanged.annotation==nil and unchanged.text=="" and unchanged.image==empty.image)
assert(A.apply({annotation={}},A.policy(nil,{masks=false})).annotation.entities==nil)
assert(A.policy({["annotation-masks"]="0"},{masks=true}).masks==false)
assert(A.same_policy(nil,A.policy()) and not A.same_policy(A.policy(),A.policy(nil,{tracks=false})))
assert(not pcall(A.policy,nil,{masks="false"}))
assert(not pcall(A.policy,{["annotation-tracks"]="invalid"}))
assert(not pcall(A.policy,nil,{unknown=true}))
local raw,effective={},{}
A.audit(raw,source);A.audit(effective,A.apply(source,A.policy(nil,{masks=false,relations=false,skeletons=false,tracks=false})))
assert(raw.polygons==1 and raw.raster_masks==1 and raw.skeletons==1 and raw.tracked_occurrences==1 and raw.relations==1)
assert((effective.polygons or 0)==0 and (effective.raster_masks or 0)==0 and (effective.skeletons or 0)==0)
assert((effective.tracked_occurrences or 0)==0 and (effective.relations or 0)==0 and effective.items==1)
local mask_only={};A.audit(mask_only,{image={},mask_file="mask.png",mask={255}})
assert(mask_only.raster_masks==1 and mask_only.unannotated==1)
assert(A.has_annotations(source) and not A.has_annotations({text="",annotation={image="bare.png",quality={caption_verified=false}}}))
assert(A.has_annotations({text="caption"}) and A.has_annotations({mask_file="mask.png"}))
assert(A.has_annotations({annotation={identity={name="",work="chapter"}}}))
assert(A.has_description(source))
assert(A.has_description({text="description française"}))
assert(A.has_description({text=" \n\t",annotation={captions={alternatives={"", " \t", "description alternative"}}}}))
for _,item in ipairs({{}, {text=""}, {text=" \r\n\t"}, {text=false},
    {mask_file="mask.png"}, {annotation={entities={{phrase="person"}},identity={name="Asha"}}},
    {text="",annotation={captions={primary="",alternatives={"", " \t\r\n"}},quality={caption_verified=true}}}}) do
  assert(not A.has_description(item))
end
assert(not A.has_description(nil))
local train,validation=A.partition(4,{1,3},2,true)
assert(#train==2 and train[1]==2 and train[2]==4 and validation[1]==1 and validation[2]==3)
train,validation=A.partition(3,{},20,true);assert(#train==3 and #validation==0)
train,validation=A.partition(1,{1},20,true);assert(#train==1 and #validation==0)
train,validation=A.partition(4,{1,3},1,false);assert(#train==4 and validation[1]==3)
assert(A.item_type()=="all" and A.item_type("annoted")=="annoted")
assert(A.item_type("described")=="described")
assert(not pcall(A.item_type,"invalid") and not pcall(A.item_type,true))
train,validation=A.partition(4,{1,3},20,true,"annoted")
assert(#train==1 and train[1]==1 and #validation==1 and validation[1]==3)
train,validation=A.partition(4,{1,3},20,true,"no-annoted")
assert(#train==2 and train[1]==2 and train[2]==4 and #validation==2)
train,validation=A.partition(2,{1},20,true,"annoted");assert(#train==1 and train[1]==1 and #validation==0)
train,validation=A.partition(2,{1},0,false,"no-annoted");assert(#train==1 and train[1]==2 and #validation==0)
train,validation=A.partition(2,{},20,true,"annoted");assert(#train==0 and #validation==0)
train,validation=A.partition(5,{2,4},20,true,"described")
assert(#train==1 and train[1]==2 and #validation==1 and validation[1]==4)
train,validation=A.partition(5,{2,4},1,false,"described")
assert(#train==2 and train[1]==2 and train[2]==4 and validation[1]==4)
train,validation=A.partition(5,{},20,true,"described");assert(#train==0 and #validation==0)
print("LUMEN_ANNOTATION_POLICY_OK")
