-- Rich report assets are serialized at a model boundary, or loaded from the
-- explicitly selected checkpoint in the separate reporting process.
local FS = dofile(ROOTWORK .. "/scripts/lua/modules/fs.lua")
local M = {}
local function contents(path)
  local file = path and io.open(path, "rb")
  if not file then return nil end
  local text = file:read("*a"); file:close(); return text
end

function M.prepare(options)
  if options.debug_json then
    local text = assert(contents(options.debug_json), "DebugJSON du rapport introuvable : " .. options.debug_json)
    return text, options.debug_json
  end
  local checkpoint = options.checkpoint_dir
  if not checkpoint or checkpoint == "" then return nil, "Aucun checkpoint ou snapshot du modèle fourni." end
  if checkpoint:lower():match("%.json$") then
    return contents(checkpoint), checkpoint
  end
  local Resume = dofile(ROOTWORK .. "/scripts/lua/modules/checkpoint_resume.lua")
  checkpoint = Resume.resolve_dir(checkpoint) or checkpoint
  if not (type(Mimir) == "table" and Mimir.Model and Mimir.Serialization and type(read_json) == "function") then
    return nil, "La capture 3D et le DebugJSON du checkpoint nécessitent l'exécution du rapport via Mímir."
  end
  local ok, result = pcall(function()
    -- A generic model is sufficient: the raw-folder reader restores the saved
    -- graph and exact tensor metadata. No training, initialization or forward.
    assert(Mimir.Model.create_empty("report_snapshot", {}))
    local loaded, why = Mimir.Serialization.load(checkpoint, "raw_folder", {
      load_layer_metadata=true, load_optimizer=true, load_tokenizer=true,
      load_encoder=false, strict_mode=false, apply_model_config=true, validate_checksums=true,
    })
    assert(loaded, tostring(why))
    local path = options.out .. ".debug.json"
    local saved, err = Mimir.Serialization.save(path, "debug_json", {
      include_visualizations=true, include_gradients=true, include_optimizer_state=true,
      include_activations=true, include_checksums=true, save_encoder=false, save_tokenizer=true,
    })
    assert(saved, tostring(err))
    return assert(contents(path)), path
  end)
  if not ok then error("Capture du checkpoint pour le rapport impossible : " .. tostring(result)) end
  return result, options.out .. ".debug.json"
end

function M.html(text, source)
  local function escape(value)
    return tostring(value or ""):gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;")
  end
  if not text then
    return "<section class='card full' id='model-inspection'><h2>Vues 3D et JSONDEBUG</h2><p>" .. escape(source) .. "</p></section>"
  end
  -- JSON-in-script data must never terminate its container, including when a
  -- token, model name or embedded offline HTML contains </script>.
  local safe = text:gsub("<", "\\u003c")
  return [[<section class="card full" id="model-inspection">
<h2>Vues 3D et JSONDEBUG du modèle</h2><p>Instantané : ]] .. escape(source) .. [[</p>
<button type="button" id="download-model-debug">Télécharger le JSONDEBUG</button>
<div id="model-3d-views"></div>
<details id="model-debug-details"><summary>Inspecter le JSONDEBUG</summary><pre id="model-debug-preview" style="white-space:pre-wrap;max-height:550px;overflow:auto"></pre></details>
<script type="application/json" id="model-debug-data">]] .. safe .. [[</script>
<script>(function(){
const data=document.getElementById('model-debug-data'), dump=JSON.parse(data.textContent);
const target=document.getElementById('model-3d-views'), views=dump.visualizations_3d||[];
function viewHtml(view){
 if(view.html)return view.html;
 const page=new DOMParser().parseFromString(dump.visualization_html_template,'text/html');
 page.getElementById('graph-data').textContent=JSON.stringify(view.document).replace(/</g,'\\u003c');
 return '<!doctype html>'+page.documentElement.outerHTML;
}
for(const view of views){const details=document.createElement('details');details.dataset.view=view.key;
const summary=document.createElement('summary');summary.textContent=view.title;details.appendChild(summary);
const frame=document.createElement('iframe');frame.title=view.title;frame.loading='lazy';frame.setAttribute('sandbox','allow-scripts');
frame.style.cssText='width:100%;height:820px;border:1px solid #3f4b61;margin-top:12px;background:#10141d';
details.appendChild(frame);details.addEventListener('toggle',()=>{if(details.open&&!frame.srcdoc)frame.srcdoc=viewHtml(view);});target.appendChild(details);}
if(!views.length){const status=document.createElement('p');status.textContent='Aucune capture 3D disponible dans ce DebugJSON.';target.appendChild(status);}
document.getElementById('download-model-debug').onclick=()=>{const blob=new Blob([data.textContent],{type:'application/json'});
const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='model.debug.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
document.getElementById('model-debug-details').addEventListener('toggle',event=>{if(event.target.open){
const inspection={...dump};delete inspection.visualizations_3d;delete inspection.visualization_html_template;
document.getElementById('model-debug-preview').textContent=JSON.stringify(inspection,null,2);}});
})();</script></section>]]
end
return M
