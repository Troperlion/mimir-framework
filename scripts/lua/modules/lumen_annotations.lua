-- Annotation metadata is audited separately from semantic conditioning.
local A = {}
function A.has_annotations(item)
  if type(item.text)=="string" and item.text:match("%S") then return true end
  if item.mask_file and item.mask_file~="" then return true end
  local function content(value)
    if type(value)=="string" then return value:match("%S")~=nil end
    if type(value)=="number" then return true end
    if type(value)=="table" then for _,child in pairs(value) do if content(child) then return true end end end
    return false
  end
  local annotation=item.annotation
  if type(annotation)~="table" then return false end
  for _,key in ipairs({"captions","entities","relations","attributes","identity","character","lighting","composition"}) do
    if content(annotation[key]) then return true end
  end
  return false
end

function A.item_type(value)
  value=value or "all"
  assert(value=="all" or value=="annoted" or value=="no-annoted" or value=="described",
    "--item-type doit valoir all, annoted, no-annoted ou described")
  return value
end

function A.partition(count, annotated, requested, holdout, item_type)
  item_type=A.item_type(item_type)
  local annotated_only=item_type=="annoted" or item_type=="described"
  local capacity=annotated_only and #annotated or count
  local target=math.min(requested,#annotated,holdout and math.max(0,capacity-1) or count)
  local validation,reserved={},{}
  for i=#annotated-target+1,#annotated do
    validation[#validation+1]=annotated[i];reserved[annotated[i]]=holdout
  end
  local eligible={};for _,index in ipairs(annotated) do eligible[index]=true end
  local train={}
  for i=1,count do
    local selected=item_type=="all" or (annotated_only and eligible[i]) or
      (item_type=="no-annoted" and not eligible[i])
    if selected and not reserved[i] then train[#train+1]=i end
  end
  return train,validation
end

local policy_flags = {enabled="annotations",relations="annotation-relations",masks="annotation-masks",
  skeletons="annotation-skeletons",tracks="annotation-tracks"}

function A.policy(opts, config)
  if type(config)=="boolean" then config={enabled=config} end
  assert(config==nil or type(config)=="table", "training.annotations doit être un objet ou un booléen")
  config=config or {};opts=opts or {}
  for key in pairs(config) do assert(policy_flags[key], "Option training.annotations inconnue : "..tostring(key)) end
  local result={}
  for key,flag in pairs(policy_flags) do
    local value=config[key]
    assert(value==nil or type(value)=="boolean", "training.annotations."..key.." doit être un booléen")
    if value==nil then value=true end
    if opts[flag]~=nil then
      local raw=tostring(opts[flag]):lower()
      assert(raw=="true" or raw=="false" or raw=="1" or raw=="0" or raw=="yes" or raw=="no" or raw=="on" or raw=="off",
        "--"..flag.." attend un booléen")
      value=raw=="true" or raw=="1" or raw=="yes" or raw=="on"
    end
    result[key]=value
  end
  return result
end

function A.same_policy(first, second)
  first=A.policy(nil,first);second=A.policy(nil,second)
  for key in pairs(policy_flags) do if first[key]~=second[key] then return false end end
  return true
end

-- Copy only metadata that changes. Image buffers and source sidecars stay intact.
-- Missing supervision remains missing; every image still belongs to the dataset.
function A.apply(item, policy)
  if policy.enabled and policy.relations and policy.masks and policy.skeletons and policy.tracks then return item end
  local result={};for key,value in pairs(item) do result[key]=value end
  if not policy.enabled or not policy.masks then result.mask=nil;result.mask_file=nil end
  if not policy.enabled then result.annotation=nil;return result end
  if type(item.annotation)~="table" then return result end
  local annotation={};for key,value in pairs(item.annotation) do annotation[key]=value end
  if not policy.relations then annotation.relations=nil end
  if type(annotation.entities)=="table" and (not policy.masks or not policy.skeletons or not policy.tracks) then
    local entities={}
    for index,entity in ipairs(annotation.entities) do
      local copy={};for key,value in pairs(entity) do copy[key]=value end
      if not policy.masks then copy.mask=nil end
      if not policy.skeletons then copy.skeleton=nil end
      if not policy.tracks then copy.track=nil end
      entities[index]=copy
    end
    annotation.entities=entities
  end
  result.annotation=annotation
  return result
end

function A.captions(primary, annotation)
  local result,seen={},{}
  local function add(text)
    if type(text)=='string' and text:match('%S') and not seen[text] then result[#result+1]=text;seen[text]=true end
  end
  add(primary)
  for _,text in ipairs(type(annotation)=='table' and type(annotation.captions)=='table' and annotation.captions.alternatives or {}) do add(text) end
  if #result==0 then result[1]=primary or '' end
  return result
end

-- Match the captions actually consumed by native Lumen training. The loader
-- exposes captions.primary (or a legacy text sidecar) as item.text.
function A.has_description(item)
  if type(item)~="table" then return false end
  for _,text in ipairs(A.captions(item.text,item.annotation)) do
    if type(text)=="string" and text:match("%S") then return true end
  end
  return false
end

function A.audit(summary,item)
  summary.items=(summary.items or 0)+1
  if item.mask_file then summary.raster_masks=(summary.raster_masks or 0)+1 end
  local a=item.annotation
  if type(a)~='table' then summary.unannotated=(summary.unannotated or 0)+1;return end
  local function count(key,n) summary[key]=(summary[key] or 0)+(n or 1) end
  count('annotated');if not tostring(item.text or ''):match('%S') then count('empty_primary') end
  local alternatives=0;for _,text in ipairs(A.captions(item.text,a)) do if text:match('%S') and text~=item.text then alternatives=alternatives+1 end end
  count('alternative_captions',alternatives)
  for _,e in ipairs(a.entities or {}) do
    count('entities');if e.bbox then count('boxes') end;if e.mask then count('polygons') end
    if e.ocr then count('ocr_regions') end;if e.track then count('tracked_occurrences') end
    if e.skeleton then count('skeletons');count('skeleton_points',#(e.skeleton.points or {}));count('skeleton_edges',#(e.skeleton.edges or {})) end
  end
  count('attributes',#(a.attributes or {}));count('relations',#(a.relations or {}))
  if a.identity then count('recognized_identities') end
  if a.character then count('character_metadata') end
  if a.quality and a.quality.caption_verified then count('captions_verified') end
  if a.quality and a.quality.relations_verified then count('relations_verified') end
end
return A
