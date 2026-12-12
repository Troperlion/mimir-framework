-- Shared dataset selection for native training entry points.
-- --dataset-index FILE|DIR, --dataset-profile NAME, --dataset-split train.
-- Historical source flags remain accepted; native loaders own file integrity.
local FS = dofile((ROOTWORK or '.')..'/scripts/lua/modules/fs.lua')
local D = {}
local function value(opts, key)
  local v=opts[key]
  if v==nil then return nil end
  assert(type(v)=='string' and v:match('%S'), '--'..key..' nécessite une valeur')
  return v
end
function D.resolve(opts, spec)
  spec=spec or {};local config=spec.config or {}
  local index_key=spec.index_key or 'dataset-index'
  local profile_key=spec.profile_key or 'dataset-profile'
  local split_key=spec.split_key or 'dataset-split'
  local index=value(opts,index_key)
  for _,key in ipairs(spec.index_aliases or {}) do local v=value(opts,key);index=index or v end
  local legacy,source_explicit
  for _,key in ipairs(spec.aliases or {'dataset-root'}) do
    local v=value(opts,key)
    if v then legacy=legacy or v;source_explicit=true end
  end
  if index and legacy and not spec.allow_index_alias then
    error('Utilisez --'..index_key..' ou un ancien chemin de dataset, pas les deux')
  end
  local structured_source,structured_index
  if index_key=='dataset-index' then
    for _,field in ipairs({'index','root','text_path'}) do
      local key='dataset.'..field;local v=value(opts,key)
      if v and not structured_source then structured_source=v;structured_index=field=='index' end
    end
  end
  local profile=(profile_key=='dataset-profile' and value(opts,'dataset.profile')) or value(opts,profile_key)
  for _,key in ipairs(spec.profile_aliases or {}) do local v=value(opts,key);profile=profile or v end
  local profile_explicit=profile~=nil or config.profile~=nil
  profile=profile or config.profile
  if profile~=nil then assert(type(profile)=='string' and profile:match('%S'),'Profil de dataset invalide') end
  local split=(split_key=='dataset-split' and value(opts,'dataset.split')) or value(opts,split_key) or config.split or 'train'
  assert(split=='train','L’entraînement utilise uniquement le split train ; validation/test restent réservés')
  local source=structured_source or index or legacy or config.index or config.root or config.text_path or spec.default
  assert(type(source)=='string' and source:match('%S'),'Dataset requis : --'..index_key..' CHEMIN (ou un ancien chemin de dataset)')
  local directory=FS.is_dir(source)
  local manifest_path=directory and FS.join(source,'dataset.index.json') or source
  local result={source=source,root=directory and source or (FS.dirname(source) or '.'),profile=profile,split=split,
    source_explicit=structured_source~=nil or index~=nil or source_explicit==true,profile_explicit=profile_explicit,
    explicit_index=structured_index==true or (not structured_source and (index~=nil or (not legacy and config.index~=nil)))}
  -- VAEText and causal LM have resume-aware manifest selection of their own.
  if spec.defer_manifest then return result end
  local candidate=directory and FS.file_exists(manifest_path) or (not directory and source:match('%.json$')~=nil)
  local manifest
  if candidate then
    local ok,document=pcall(read_json,manifest_path)
    if ok and type(document)=='table' and document.schema=='mimir.dataset_index' then manifest=document
    elseif directory or result.explicit_index then error('Index dataset invalide : '..manifest_path) end
  end
  if manifest then
    assert(manifest.version==1,'Index Mímir version 1 requis')
    result.profile=profile or manifest.default_profile
    assert(type(result.profile)=='string' and result.profile~='', 'Profil par défaut du dataset invalide')
    local metadata=type(manifest.profiles)=='table' and manifest.profiles[result.profile]
    assert(type(metadata)=='table','Profil de dataset inconnu : '..result.profile)
    if spec.formats then
      local accepted=false;for _,format in ipairs(spec.formats) do if metadata.format==format then accepted=true end end
      assert(accepted,'Format de dataset incompatible : '..tostring(metadata.format)..' ; attendu : '..table.concat(spec.formats,', '))
    end
    result.index=manifest_path;result.format=metadata.format;result.metadata=metadata
  else
    assert(not result.explicit_index,'Index du dataset introuvable ou invalide : '..manifest_path)
    assert(profile==nil,'--'..profile_key..' nécessite un dataset.index.json')
  end
  return result
end
function D.load(selection,w,h,min_modalities,use_cache,cache_path,max_ram_mb,lazy)
  return Mimir.Dataset.load(selection.source,w,h,min_modalities,use_cache,cache_path,max_ram_mb,lazy,selection.profile,selection.split)
end
function D.read_text(selection)
  -- Preserve the historical single-file corpus path without passing it through
  -- an image/directory scanner. Indexed/directory sources use native validation.
  if not selection.index and not FS.is_dir(selection.source) then
    local file=assert(io.open(selection.source,'rb'),'Corpus illisible : '..selection.source)
    local text=file:read('*a');file:close();return text
  end
  local ok,n=D.load(selection,nil,nil,1,false,nil,64,true);assert(ok,n)
  local parts,bytes={},0
  local limit=selection.metadata and selection.metadata.max_corpus_bytes or 512*1024*1024
  for i=1,n do
    local item,err=Mimir.Dataset.get(i,false);assert(type(item)=='table',err)
    if type(item.text)=='string' and item.text~='' then
      bytes=bytes+#item.text+(#parts>0 and 1 or 0)
      assert(bytes<=limit,'Corpus trop volumineux pour cet entraînement en mémoire')
      parts[#parts+1]=item.text
    end
  end
  assert(#parts>0,'Dataset texte vide pour le profil/split sélectionné')
  return table.concat(parts,'\n')
end
return D
