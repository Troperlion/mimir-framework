'use strict';
const $ = id => document.getElementById(id);
const csrf = document.querySelector('meta[name="csrf-token"]').content;
let dataset = null, index = -1, annotation = null, revision = null, selected = -1, dirty = false, busy = false, gesture = null, forceDraw = false, skeletonTarget = null, forceMask = null, pendingCreation = null, importedMasks = {};
let annotationUndo=[],annotationRedo=[],annotationSnapshot='',savedAnnotationSnapshot='',activeOllamaRequest=null;
const datasetBrowserState={folder:'',query:'',kind:'',page:0};
let linkResults = [], focusedLink = null, linkResultsSignature = '';
let pngConversionRunning=false,pngCancelRequested=false;
const canvas = $('canvas'), ctx = canvas.getContext('2d'), img = $('image');
const stage=$('stage'),stageContent=$('stage-content');
let imageZoom=1;
let cursorPointer=null;
let overlayRoot=null,identityColor=AnnotationOverlays.palette();
const hiddenEntities=new Set();
const overlayKinds=['all','boxes','masks','skeletons','faces','relations','labels'];
const editorTabs=['description','entities','relations','context'];
function selectEditorTab(name,focus=false) {
  for(const tab of editorTabs) {
    const active=tab===name,button=$(`editor-tab-${tab}`),panel=$(`editor-panel-${tab}`);
    button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;panel.hidden=!active;
  }
  if(focus)$(`editor-tab-${name}`).focus();
}
for(const tab of editorTabs) {
  $(`editor-tab-${tab}`).onclick=()=>selectEditorTab(tab);
  $(`editor-tab-${tab}`).onkeydown=event=>{
    const current=editorTabs.indexOf(tab);let next=null;
    if(event.key==='ArrowRight')next=(current+1)%editorTabs.length;
    else if(event.key==='ArrowLeft')next=(current+editorTabs.length-1)%editorTabs.length;
    else if(event.key==='Home')next=0;else if(event.key==='End')next=editorTabs.length-1;
    if(next!==null){event.preventDefault();selectEditorTab(editorTabs[next],true);}
  };
}
selectEditorTab('description');
function selectWorkspacePage(page) {
  const annotationPage=page==='annotation' && Boolean(dataset?.images.length);
  const configPage=page==='config';
  $('workspace').hidden=!configPage && !dataset;
  $('configuration-page').hidden=!configPage;
  $('filesystem-page').hidden=annotationPage || configPage;
  $('annotation-page').hidden=!annotationPage;
  $('page-files').setAttribute('aria-selected',String(!annotationPage && !configPage));
  $('page-config').setAttribute('aria-selected',String(configPage));
  if(configPage)loadAgentSettings().catch(e=>{ $('agent-status').textContent=e.message; });
  $('page-annotation').setAttribute('aria-selected',String(annotationPage));
  updatePageTitle();
}
$('page-config').onclick=()=>selectWorkspacePage('config');
$('page-files').onclick=()=>selectWorkspacePage('files');
$('page-annotation').onclick=()=>selectWorkspacePage('annotation');
function overlayVisible(kind){return $('overlay-all').checked && $('overlay-'+kind).checked;}
function entityColor(entity){return entity.track?.id?identityColor(entity.track.id):AnnotationOverlays.roleColor(entity.role);}
function entityShapeVisible(entity){return Boolean(entity && !hiddenEntities.has(entity.id) && overlayVisible(entity.mask?'masks':'boxes'));}
function revealOverlay(kind,entity){$('overlay-all').checked=true;$('overlay-'+kind).checked=true;if(entity)hiddenEntities.delete(entity.id);}
function colorBadge(text,color){const badge=document.createElement('span');badge.className='color-badge';badge.style.setProperty('--trace-color',color);badge.textContent=text;return badge;}
let legendSignature='';
function updateOverlayLegend(){
  if(!annotation)return;
  const entries=new Map();
  for(const entity of annotation.entities){
    entries.set('Rôle : '+entity.role,AnnotationOverlays.roleColor(entity.role));
    if(entity.track?.id)entries.set(`Suivi : ${entity.track.name || entity.track.id} (${entity.track.id})`,entityColor(entity));
    for(const joint of entity.skeleton?.points || [])entries.set('Point : '+jointRole(joint),AnnotationOverlays.roleColor(jointRole(joint)));
  }
  const signature=JSON.stringify([...entries]);
  if(signature!==legendSignature){legendSignature=signature;$('overlay-legend').replaceChildren(...[...entries].map(([text,color])=>colorBadge(text,color)));}
  // Update swatches without rebuilding the inputs currently being edited.
  [...$('entities').children].forEach((card,i)=>{
    const entity=annotation.entities[i],row=card.querySelector('.entity-swatches');if(!entity || !row)return;
    const badges=row.querySelectorAll('.color-badge');
    if(badges[0]){badges[0].textContent='Rôle : '+entity.role;badges[0].style.setProperty('--trace-color',AnnotationOverlays.roleColor(entity.role));}
    if(entity.track?.id){const badge=badges[1] || colorBadge('',entityColor(entity));badge.textContent='Suivi : '+(entity.track.name || entity.track.id);badge.style.setProperty('--trace-color',entityColor(entity));if(!badges[1])row.insertBefore(badge,row.lastChild);}
    else badges[1]?.remove();
  });
}
for(const kind of overlayKinds){
  try{const stored=JSON.parse(localStorage.getItem('mimir-overlay-visibility') || '{}');if(typeof stored[kind]==='boolean')$('overlay-'+kind).checked=stored[kind];}catch{}
  $('overlay-'+kind).onchange=()=>{
    // Cancel an unfinished gesture before disabling its overlay.
    cancelCanvasGesture();
    gesture=null;forceDraw=false;forceMask=null;skeletonTarget=null;
    try{localStorage.setItem('mimir-overlay-visibility',JSON.stringify(Object.fromEntries(overlayKinds.map(k=>[k,$('overlay-'+k).checked]))));}catch{}
    draw();
  };
}

function message(text = '', error = false) { $('message').textContent = text; $('message').className = error ? 'error' : ''; }
function skeletonVisionCrop(bbox) {
  const width=img.naturalWidth,height=img.naturalHeight;
  if(!img.complete || !width || !height || !Array.isArray(bbox) || bbox.length!==4)throw new Error('Image ou boîte du personnage indisponible.');
  const [x1,y1,x2,y2]=bbox;
  if(![x1,y1,x2,y2].every(Number.isFinite) || x1<0 || y1<0 || x2>1 || y2>1 || x1>=x2 || y1>=y2)throw new Error('Boîte du personnage invalide.');
  const left=Math.max(0,Math.floor(x1*width-(x2-x1)*width*.2));
  const top=Math.max(0,Math.floor(y1*height-(y2-y1)*height*.2));
  const right=Math.min(width,Math.ceil(x2*width+(x2-x1)*width*.2));
  const bottom=Math.min(height,Math.ceil(y2*height+(y2-y1)*height*.2));
  const cropWidth=right-left,cropHeight=bottom-top;
  if(cropWidth<1 || cropHeight<1)throw new Error('Boîte du personnage trop petite pour être analysée.');
  const scale=Math.min(1,1024/cropWidth,(dataset?.vision_resize_height ?? 1024)/cropHeight);
  const preview=document.createElement('canvas');
  preview.width=Math.max(1,Math.round(cropWidth*scale));preview.height=Math.max(1,Math.round(cropHeight*scale));
  const context=preview.getContext('2d');
  context.fillStyle='#fff';context.fillRect(0,0,preview.width,preview.height);
  context.drawImage(img,left,top,cropWidth,cropHeight,0,0,preview.width,preview.height);
  return {
    image_data:preview.toDataURL('image/jpeg',.84),
    bbox:[(x1*width-left)/cropWidth,(y1*height-top)/cropHeight,(x2*width-left)/cropWidth,(y2*height-top)/cropHeight],
    crop:{left:left/width,top:top/height,width:cropWidth/width,height:cropHeight/height}
  };
}
function visionDetectionPreview() {
  const width=img.naturalWidth,height=img.naturalHeight;
  if(!img.complete || !width || !height)throw new Error('Image indisponible pour l’analyse visuelle.');
  const scale=Math.min(1,1024/width,(dataset?.vision_resize_height ?? 1024)/height);
  const preview=document.createElement('canvas');
  preview.width=Math.max(1,Math.round(width*scale));preview.height=Math.max(1,Math.round(height*scale));
  const context=preview.getContext('2d');
  context.drawImage(img,0,0,width,height,0,0,preview.width,preview.height);
  return preview.toDataURL('image/jpeg',.84);
}
async function api(name, data, options={}) {
  if (name !== 'scan') data = {...data, dataset_root:dataset?.root};
  const res = await fetch(`api/${name}.php`, {method:'POST', headers:{'Content-Type':'application/json','X-CSRF-Token':csrf}, body:JSON.stringify(data),signal:options.signal});
  const value = await res.json(); if (!res.ok || value.error) throw new Error(value.error || `Erreur ${res.status}`); return value;
}
async function ollamaApi(name,data,labelText) {
  if(activeOllamaRequest)throw new Error('Une requête Ollama est déjà en cours.');
  const controller=new AbortController();activeOllamaRequest=controller;
  message('');
  $('ollama-progress-label').textContent=labelText;$('ollama-progress').hidden=false;$('cancel-ollama').disabled=false;
  $('image-analysis-overlay').hidden=false;$('stage').setAttribute('aria-busy','true');
  try{
    const result=await api(name,data,{signal:controller.signal});
    if(controller.signal.aborted)throw new DOMException('Requête annulée.','AbortError');
    return result;
  }
  finally{
    if(activeOllamaRequest===controller){
      activeOllamaRequest=null;$('ollama-progress').hidden=true;$('cancel-ollama').disabled=false;
      $('image-analysis-overlay').hidden=true;$('stage').removeAttribute('aria-busy');
    }
  }
}
function status(text) { $('status').textContent = text; $('status').classList.toggle('dirty', dirty); }
function updateHistoryButtons() {
  $('undo').disabled=busy || annotationUndo.length===0;
  $('redo').disabled=busy || annotationRedo.length===0;
}
function changed() {
  if(!annotation)return;
  const next=JSON.stringify(annotation);
  if(annotationSnapshot && next!==annotationSnapshot) {
    annotationUndo.push(annotationSnapshot);
    if(annotationUndo.length>50)annotationUndo.shift();
    annotationRedo=[];
  }
  annotationSnapshot=next;dirty=next!==savedAnnotationSnapshot;
  status(dirty?'Modifiée · non sauvegardée':'Annotation sauvegardée');
  updateHistoryButtons();draw();
}
function restoreAnnotationHistory(undo) {
  if(busy || !annotation)return;
  const source=undo?annotationUndo:annotationRedo,target=undo?annotationRedo:annotationUndo;
  if(!source.length)return;
  target.push(JSON.stringify(annotation));
  annotation=JSON.parse(source.pop());annotationSnapshot=JSON.stringify(annotation);
  dirty=annotationSnapshot!==savedAnnotationSnapshot;selected=Math.min(selected,annotation.entities.length-1);
  gesture=null;skeletonTarget=null;forceDraw=false;forceMask=null;
  status(dirty?'Modifiée · non sauvegardée':'Annotation sauvegardée');
  renderForm();renderSegments();draw();updateHistoryButtons();
}
function updatePageTitle(resource=null) {
  const item=resource ?? dataset?.images[index];
  const title=$('page-config').getAttribute('aria-selected')==='true' ? 'MIMIR / CONFIGURATION'
    : $('page-annotation').getAttribute('aria-selected')==='true' && item ? `MIMIR / DATASET / ${item}`
    : 'MIMIR / FILESYSTEM';
  $('page-breadcrumb').textContent=title;document.title=title;
}
function setDatasetSetupVisible(visible) {
  $('dataset-setup').hidden=!visible;
  $('manage-dataset').hidden=!dataset;
  $('manage-dataset').textContent=visible?'Fermer les options':'Ouvrir un autre dataset';
}
$('manage-dataset').onclick=()=>setDatasetSetupVisible($('dataset-setup').hidden);
function discard() { return !dirty || confirm('Des modifications ne sont pas sauvegardées. Les abandonner ?'); }
function progress() {
  const total = dataset.images.length, done = dataset.annotated.length, percent = total ? done / total * 100 : 0;
  $('counter').textContent = `Média ${index + 1} / ${total}`;
  $('counts').textContent = `Annotées : ${done} · Restantes : ${total - done} · Progression : ${percent.toFixed(1)} %`;
  $('progress').value = percent; $('prev').disabled = index <= 0; $('next').disabled = index >= total - 1;
  $('last').disabled = !dataset.state.last_annotation;
}
function renderDatasetBrowser() {
  if(!dataset)return;
  const entries=dataset.images.map(path=>({
    path,kind:dataset.media[path]?.kind || 'image',bytes:dataset.media[path]?.bytes ?? null,
    annotated:dataset.annotated.includes(path)
  }));
  const view=AnnotatorDatasetBrowser.browseDataset(entries,datasetBrowserState);
  datasetBrowserState.page=view.page;
  const breadcrumb=$('dataset-breadcrumb');
  breadcrumb.replaceChildren(button('Racine',()=>{datasetBrowserState.folder='';datasetBrowserState.page=0;renderDatasetBrowser();}));
  let path='';
  for(const part of datasetBrowserState.folder.split('/').filter(Boolean)) {
    path+=(path?'/':'')+part;const folder=path;
    breadcrumb.append(' / ',button(part,()=>{datasetBrowserState.folder=folder;datasetBrowserState.page=0;renderDatasetBrowser();}));
  }
  const rows=$('dataset-files');rows.replaceChildren();
  const folders=view.rows.filter(entry=>entry.folder),files=view.rows.filter(entry=>!entry.folder);
  function groupHeading(title,count) {
    const row=document.createElement('tr');row.className='filesystem-group';
    const heading=document.createElement('th');heading.scope='rowgroup';heading.colSpan=4;heading.textContent=`${title} (${count})`;row.append(heading);rows.append(row);
  }
  if(folders.length)groupHeading('Dossiers',folders.length);
  for(const entry of folders) {
    const row=document.createElement('tr');
    row.className='folder-row';
    const name=document.createElement('td'),kind=document.createElement('td');
    name.append(button('📁 '+entry.name,()=>{datasetBrowserState.folder=entry.folder;datasetBrowserState.page=0;renderDatasetBrowser();}));
    kind.textContent='Dossier';row.append(name,kind,document.createElement('td'),document.createElement('td'));
    rows.append(row);
  }
  if(files.length)groupHeading('Médias',files.length);
  for(const entry of files) {
    const row=document.createElement('tr'),name=document.createElement('td'),kind=document.createElement('td'),state=document.createElement('td'),size=document.createElement('td');
    row.classList.toggle('selected',dataset.images[index]===entry.path);
    name.append(button(entry.name,()=>{const target=dataset.images.indexOf(entry.path);if(target>=0)navigate(target,'annotation');}));
    kind.textContent={image:'Image',video:'Vidéo',audio:'Audio',text:'Texte'}[entry.kind] || entry.kind;
    state.textContent=entry.annotated?'JSON':'À vérifier';
    size.textContent=entry.bytes===null?'—':new Intl.NumberFormat('fr').format(entry.bytes)+' o';
    row.append(name,kind,state,size);rows.append(row);
  }
  $('dataset-browser-status').textContent=view.rows.length
    ? `${view.items} ressource(s) dans les filtres · ${view.total} entrée(s) ici`
    : 'Aucune ressource dans ce dossier ou pour ces filtres.';
  $('dataset-page').textContent=`${view.page+1} / ${view.pages}`;
  $('dataset-previous').disabled=view.page===0;$('dataset-next').disabled=view.page+1===view.pages;
}
for(const id of ['dataset-search','dataset-kind'])$(id).addEventListener(id==='dataset-search'?'input':'change',()=>{
  datasetBrowserState[id==='dataset-search'?'query':'kind']=$(id).value;
  datasetBrowserState.page=0;renderDatasetBrowser();
});
$('dataset-previous').onclick=()=>{datasetBrowserState.page--;renderDatasetBrowser();};
$('dataset-next').onclick=()=>{datasetBrowserState.page++;renderDatasetBrowser();};
async function prepareMaskBoxes(next) {
  const found={};
  for(const [image, masks] of Object.entries(next.mask_links || {})) {
    found[image]=[];
    for(const source of masks) {
      const url=`api/image.php?image=${encodeURIComponent(source)}&dataset_root=${encodeURIComponent(next.root)}`;
      const bitmap=await createImageBitmap(await (await fetch(url)).blob());
      const width=bitmap.width,height=bitmap.height;
      const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
      const context=canvas.getContext('2d',{willReadFrequently:true});context.drawImage(bitmap,0,0);
      const pixels=context.getImageData(0,0,width,height).data;
      bitmap.close();
      const corners=[0,(width-1)*4,((height-1)*width)*4,(height*width-1)*4];
      const colorAt=offset=>[pixels[offset],pixels[offset+1],pixels[offset+2],pixels[offset+3]].join(',');
      const cornerColors=corners.map(colorAt);
      const background=cornerColors.find(color=>cornerColors.filter(value=>value===color).length>=2);
      let minX=width,minY=height,maxX=-1,maxY=-1;
      for(let y=0;y<height;y++)for(let x=0;x<width;x++) {
        const offset=(y*width+x)*4;
        const color=colorAt(offset);
        const foreground=background ? color!==background : pixels[offset+3]>0 &&
          (pixels[offset]!==0 || pixels[offset+1]!==0 || pixels[offset+2]!==0);
        if(foreground && pixels[offset+3]>0) {minX=Math.min(minX,x);minY=Math.min(minY,y);maxX=Math.max(maxX,x);maxY=Math.max(maxY,y);}
      }
      if(maxX>=minX && maxY>=minY)found[image].push({source,bbox:[minX/width,minY/height,(maxX+1)/width,(maxY+1)/height]});
    }
  }
  importedMasks=found;
}
async function run(fn) { if (busy) return; busy = true; updateCanvasCursor(); updatePngButton(); updateHistoryButtons(); document.body.setAttribute('aria-busy','true'); document.querySelectorAll('.editor-fields').forEach(fields=>{ fields.disabled=true; }); $('configuration-page').inert=true; document.querySelector('.viewer').inert = true; $('page-navigation').inert = true; $('workspace-navigation').inert = true; $('open').inert = true; $('create-form').inert = true; try { await fn(); } catch (e) { message(e.name==='AbortError'?'Requête Ollama annulée.':e.message,e.name!=='AbortError'); } finally { busy = false; document.body.removeAttribute('aria-busy'); document.querySelectorAll('.editor-fields').forEach(fields=>{ fields.disabled=false; }); $('configuration-page').inert=false; document.querySelector('.viewer').inert = false; $('page-navigation').inert = false; $('workspace-navigation').inert = false; $('open').inert = false; $('create-form').inert = false; updateCanvasCursor(); updatePngButton(); updateHistoryButtons(); } }
function input(value, onInput, placeholder = '') { const el = document.createElement('input'); el.value = value; el.placeholder = placeholder; el.setAttribute('aria-label', placeholder); el.oninput = () => { onInput(el.value); changed(); }; return el; }
function button(text, action) { const el = document.createElement('button'); el.type = 'button'; el.textContent = text; el.onclick = event => { event.stopPropagation(); action(); }; return el; }
function select(value, values, onChange, label, optionLabels={}) {
  const el = document.createElement('select'); el.setAttribute('aria-label', label);
  for (const v of [...new Set([value, ...values])]) { const option = document.createElement('option'); option.value = v; option.textContent = (Object.hasOwn(optionLabels,v)?optionLabels[v]:v) || (label === 'Point parent' ? 'Aucune liaison' : 'Choisir une entité'); el.append(option); }
  el.value = value; el.onchange = () => { onChange(el.value); changed(); }; return el;
}
function label(text, el) { const wrapper = document.createElement('label'); wrapper.append(document.createTextNode(text), el); return wrapper; }
function newEntity(box) { let n = 1; while (annotation.entities.some(e => e.id === `entity_${n}`)) n++; const entity = {id:`entity_${n}`,phrase:'',role:'object'}; hiddenEntities.delete(entity.id); if (box) entity.bbox = box; annotation.entities.push(entity); selected = annotation.entities.length - 1; changed(); renderEntities(); renderRecords(); draw(); return entity; }
function maskBounds(points) {
  return [Math.min(...points.map(p=>p[0])),Math.min(...points.map(p=>p[1])),Math.max(...points.map(p=>p[0])),Math.max(...points.map(p=>p[1]))];
}
function polygonArea(points) {
  return Math.abs(points.reduce((sum,p,i)=>sum+p[0]*points[(i+1)%points.length][1]-points[(i+1)%points.length][0]*p[1],0))/2;
}
function pointInPolygon(p, points) {
  let inside=false;
  for(let i=0,j=points.length-1;i<points.length;j=i++) {
    const [x,y]=points[i],[xx,yy]=points[j];
    if((y>p[1])!==(yy>p[1]) && p[0]<(xx-x)*(p[1]-y)/(yy-y)+x)inside=!inside;
  }
  return inside;
}
function simplifyMaskTrace(points, rect, tolerance=1.5) {
  if(points.length<=3)return points;
  const keep=new Uint8Array(points.length);keep[0]=keep[points.length-1]=1;
  const distance=(p,a,b)=>{
    const px=p[0]*rect.w,py=p[1]*rect.h,ax=a[0]*rect.w,ay=a[1]*rect.h,bx=b[0]*rect.w,by=b[1]*rect.h;
    const dx=bx-ax,dy=by-ay,length=dx*dx+dy*dy;
    const t=length?Math.max(0,Math.min(1,((px-ax)*dx+(py-ay)*dy)/length)):0;
    return Math.hypot(px-(ax+t*dx),py-(ay+t*dy));
  };
  const stack=[[0,points.length-1]];
  while(stack.length){
    const [start,end]=stack.pop();let farthest=tolerance,index=-1;
    for(let i=start+1;i<end;i++){const d=distance(points[i],points[start],points[end]);if(d>farthest){farthest=d;index=i;}}
    if(index>=0){keep[index]=1;stack.push([index,end],[start,index]);}
  }
  const simplified=points.filter((_,i)=>keep[i]);
  return simplified.length>=3?simplified:points;
}
function finishMaskPolygon() {
  if(gesture?.type!=='mask-polygon')return;
  const current=gesture;gesture=null;
  setMask(current.points,current.target,current.kind);
}
function startMaskTrace(target,kind,mode='freehand') {
  revealOverlay('masks',target>=0?annotation.entities[target]:undefined);
  selected=target;forceDraw=false;skeletonTarget=null;forceMask={target,kind,mode};renderEntities();draw();
  message(mode==='polygon'
    ? 'Cliquez le long du contour, puis cliquez près du premier point ou appuyez sur Entrée. Retour arrière annule le dernier point ; Échap annule le tracé.'
    : 'Glissez le long du contour pour tracer le masque. Échap pour annuler.');
}
function setMask(points, target, kind = 'decor') {
  if(points.length<3 || polygonArea(points)<=1e-8) { message('Masque ignoré : tracez une forme fermée avec une aire visible.',true);return; }
  let entity;
  if(target>=0) entity=annotation.entities[target];
  else {
    const prefix=kind==='ocr'?'ocr':'decor';let n=1;while(annotation.entities.some(e=>e.id===`${prefix}_${n}`))n++;
    entity=kind==='ocr'?{id:`${prefix}_${n}`,phrase:'texte dans l’image',role:'text'}:{id:`${prefix}_${n}`,phrase:'décor',role:'background'};
    annotation.entities.push(entity);target=annotation.entities.length-1;
  }
  entity.mask={type:'polygon',points};
  entity.bbox=maskBounds(points);
  if(kind==='ocr')entity.ocr ||= {text:'',translation:'',source_language:'',target_language:'',tags:[]};
  selected=target;changed();renderEntities();renderRecords();draw();
  message(kind==='ocr'?'Zone OCR créée. Saisissez le texte, sa traduction, les langues et les tags dans sa fiche.':kind==='track'?'Masque de l’occurrence suivie enregistré.':'Masque enregistré comme entité de décor. Décrivez-le et liez-y les points du personnage.');
}
function renameEntity(entity, next) {
  const prev = entity.id; entity.id = next; if(hiddenEntities.delete(prev))hiddenEntities.add(next);
  for (const a of annotation.attributes) if (a.entity === prev) a.entity = next;
  for (const r of annotation.relations) { if (r.subject === prev) r.subject = next; if (r.object === prev) r.object = next; }
  for (const e of annotation.entities) for (const p of e.skeleton?.points || []) if(p.entities) p.entities=p.entities.map(id=>id===prev?next:id);
  renderRecords(); draw();
}
function renderEntities() {
  $('entities').replaceChildren();
  annotation.entities.forEach((entity, i) => {
    const card = document.createElement('div'); card.className = `entity${selected === i ? ' selected' : ''}`;
    const swatches=document.createElement('div');swatches.className='entity-swatches';
    swatches.append(colorBadge('Rôle : '+entity.role,AnnotationOverlays.roleColor(entity.role)));
    if(entity.track?.id)swatches.append(colorBadge('Suivi : '+(entity.track.name || entity.track.id),entityColor(entity)));
    const visibility=document.createElement('input');visibility.type='checkbox';visibility.checked=!hiddenEntities.has(entity.id);visibility.onchange=()=>{if(visibility.checked)hiddenEntities.delete(entity.id);else {if(selected===i)cancelCanvasGesture();if(skeletonTarget?.entity===entity)skeletonTarget=null;hiddenEntities.add(entity.id);if(selected===i){selected=-1;card.classList.remove('selected');}}draw();};
    const toggle=label('Afficher le tracé',visibility);toggle.className='check';toggle.onclick=e=>e.stopPropagation();swatches.append(toggle);card.append(swatches);
    card.onclick = () => { selected = i; for (const [j, el] of [...$('entities').children].entries()) el.classList.toggle('selected', j === i); draw(); };
    const row = document.createElement('div'); row.className = 'mini-row';
    row.append(label('Identifiant', input(entity.id, v => renameEntity(entity, v), 'Identifiant')), label('Rôle', select(entity.role, ['primary_subject','secondary_subject','object','background'], v => { entity.role = v; renderEntities(); }, 'Rôle')));
    card.append(row, label('Description de l’entité', input(entity.phrase, v => { entity.phrase = v; }, 'Une femme aux cheveux noirs')));
    const trackRow=document.createElement('div');trackRow.className='mini-row';
    const trackId=input(entity.track?.id || '',()=>syncTrack(), 'ex. personnage-asha');trackId.setAttribute('list','track-identities');
    const trackName=input(entity.track?.name || '',()=>syncTrack(), 'Nom explicite du personnage');
    function syncTrack() {
      if(trackId.value.trim() || trackName.value.trim()) entity.track={id:trackId.value.trim(),name:trackName.value.trim()};
      else delete entity.track;
      draw();
    }
    trackId.addEventListener('change',()=>{
      const known=dataset?.identities?.find(item=>item.id===trackId.value);
      if(known) trackName.value=known.name;
      syncTrack();renderIdentityChoices();changed();
    });
    trackRow.append(label('ID de suivi (partagé entre images)',trackId),label('Nom de suivi',trackName));
    const trackHint=document.createElement('small');trackHint.className='wide';trackHint.textContent=entity.track
      ? `Suivi : ${entity.track.name || 'nom à compléter'} · identifiant ${entity.track.id || 'à compléter'}`
      : 'Pour suivre cette entité dans d’autres images, tracez son masque puis renseignez le même ID et le même nom.';
    card.append(trackRow,trackHint);
    if(entity.ocr) {
      const ocr=document.createElement('div');ocr.className='ocr-fields';
      const ocrText=document.createElement('textarea');ocrText.rows=2;ocrText.value=entity.ocr.text || '';ocrText.placeholder='Texte exact reconnu dans la zone';ocrText.setAttribute('aria-label','Texte OCR source');
      ocrText.oninput=()=>{entity.ocr.text=ocrText.value;changed();};
      const translation=document.createElement('textarea');translation.rows=2;translation.value=entity.ocr.translation || '';translation.placeholder='Traduction facultative';translation.setAttribute('aria-label','Traduction OCR');
      translation.oninput=()=>{entity.ocr.translation=translation.value;changed();};
      const sourceLanguage=input(entity.ocr.source_language || '',v=>{entity.ocr.source_language=v;},'ja');
      const targetLanguage=input(entity.ocr.target_language || '',v=>{entity.ocr.target_language=v;},'fr');
      const tags=input((entity.ocr.tags || []).join(', '),v=>{entity.ocr.tags=v.split(',').map(tag=>tag.trim()).filter(Boolean);},'dialogue, enseigne, SFX');
      ocr.append(label('Texte source',ocrText),label('Traduction',translation));
      const languages=document.createElement('div');languages.className='mini-row';languages.append(label('Langue source',sourceLanguage),label('Langue cible',targetLanguage));ocr.append(languages,label('Tags OCR (séparés par des virgules)',tags));
      card.append(ocr);
    }
    const coordinates = document.createElement('small'); coordinates.textContent = entity.text_span ? `Passage : caractères ${entity.text_span.start} à ${entity.text_span.end} · ${entity.text_span.text}` : entity.mask
      ? `Masque polygonal · ${entity.mask.points.length} sommets · boîte englobante : ${(entity.bbox || maskBounds(entity.mask.points)).map(v => v.toFixed(3)).join(', ')}`
      : entity.bbox ? `BBox : ${entity.bbox.map(v => v.toFixed(3)).join(', ')}` : 'Sans boîte · sélectionnez cette entité et dessinez sur une zone libre.';
    renderSkeleton(entity, card);
    const drawBox=button('Sélectionner / dessiner', () => { revealOverlay('boxes',entity); selected = i; forceDraw = true; forceMask = null; skeletonTarget = null; renderEntities(); draw(); message('Glissez sur l’image pour dessiner la boîte de cette entité.'); });
    drawBox.disabled=Boolean(entity.mask);
    const traceMask=button(entity.mask?'Redessiner le masque':'Tracer un masque',()=>startMaskTrace(i,entity.ocr?'ocr':entity.track?.id?'track':'decor'));
    const traceMaskPoints=button('Contour par points',()=>startMaskTrace(i,entity.ocr?'ocr':entity.track?.id?'track':'decor','polygon'));
    const refineContour=!entity.mask && entity.bbox ? button('Détourer depuis la boîte',()=>run(async()=>{
      const currentIndex=annotation.entities.indexOf(entity);if(currentIndex<0 || entity.mask)return;
      const result=await api('segment',{image:dataset.images[index],bbox:entity.bbox});
      if(entity.mask)return;
      entity.mask={type:'polygon',points:result.points};entity.bbox=maskBounds(result.points);
      selected=currentIndex;changed();renderEntities();draw();
      message('Contour proposé automatiquement. Vérifiez-le avant de sauvegarder.');
    })) : null;
    card.append(coordinates, document.createElement('br'), traceMask, traceMaskPoints, ...(refineContour?[refineContour]:[]), drawBox, button('Supprimer l’entité', () => {
      if (!confirm(`Supprimer ${entity.id}, ses attributs et ses relations ?`)) return;
      hiddenEntities.delete(entity.id); annotation.entities.splice(i,1); for(const e of annotation.entities) for(const p of e.skeleton?.points || []) if(p.entities) p.entities=p.entities.filter(id=>id!==entity.id); skeletonTarget=null; annotation.attributes = annotation.attributes.filter(a => a.entity !== entity.id); annotation.relations = annotation.relations.filter(r => r.subject !== entity.id && r.object !== entity.id); selected = -1; changed(); renderEntities(); renderRecords(); draw();
    })); $('entities').append(card);
  });
  renderIdentityChoices();
}
function renderIdentityChoices() {
  const choices=$('track-identity');if(!choices)return;
  const current=choices.value;choices.replaceChildren(new Option('Choisir une identité suivie',''));
  for(const identity of dataset?.identities || []) {
    const option=new Option(`${identity.name} · ${identity.id} · ${identity.images.length} image(s)`,identity.id);
    if(identity.conflicting_names?.length)option.textContent+=` · noms divergents : ${identity.conflicting_names.join(', ')}`;
    choices.append(option);
  }
  choices.value=(dataset?.identities || []).some(item=>item.id===current)?current:'';
  const datalist=$('track-identities');datalist.replaceChildren();
  for(const identity of dataset?.identities || []) {
    const option=document.createElement('option');option.value=identity.id;option.label=`${identity.name} (${identity.images.length} image(s))`;datalist.append(option);
  }
}
async function uploadImage(file, relativePath, root) {
  const body=new FormData();body.append('file',file,file.name);body.append('relative_path',relativePath);body.append('dataset_root',root);
  const response=await fetch('api/upload.php',{method:'POST',headers:{'X-CSRF-Token':csrf},body});
  const result=await response.json();
  if(!response.ok || result.error)throw new Error(result.error || `Erreur ${response.status}`);
  return result;
}
function selectedImportFiles() {
  const files=[...$('import-files').files,...$('import-folder').files];
  return files.map(file=>({file,path:file.webkitRelativePath || file.name}));
}
function importPathForFile(path) {
  return path.split('/').filter(Boolean).map(part=>part.normalize('NFC')).join('/');
}
let directoryBrowserPath='', directoryPickerMode='parent';
async function showDirectory(path) {
  const result=await api('directories',{path});directoryBrowserPath=result.path;
  $('directory-current').textContent=result.path;
  $('directory-up').disabled=!result.parent;
  $('directory-up').onclick=()=>{if(result.parent)showDirectory(result.parent).catch(error=>message(error.message,true));};
  const list=$('directory-list');list.replaceChildren();
  if(!result.directories.length) {
    const empty=document.createElement('p');empty.textContent='Aucun sous-dossier accessible.';list.append(empty);
  }
  for(const entry of result.directories) {
    const item=document.createElement('button');item.type='button';item.textContent=`Dossier : ${entry.name}`;
    item.onclick=()=>showDirectory(entry.path).catch(error=>message(error.message,true));list.append(item);
  }
}
async function openDirectoryPicker(path, mode) {
  directoryPickerMode=mode;
  $('directory-title').textContent=mode==='parent'
    ? 'Choisir le dossier parent du nouveau dataset'
    : 'Choisir le dataset à ouvrir ou modifier';
  $('directory-select').textContent=mode==='parent'?'Choisir ce dossier parent':'Ouvrir / modifier ce dataset';
  await showDirectory(path || '/');
  $('directory-dialog').showModal();
}
async function createDataset(event) {
  event.preventDefault();
  run(async()=>{
    if(!discard())return;
    const parent=$('dataset-parent').value.trim(),name=$('dataset-name').value.trim();
    const dataset_type=$('dataset-type').value,image_format=$('image-format').value;
    if(!dataset_type)throw new Error('Choisissez un type de dataset.');
    const files=selectedImportFiles();
    if(!parent || !name)throw new Error('Choisissez un dossier parent et un nom de dataset.');
    if(!files.length)throw new Error('Sélectionnez des médias ou un dossier à importer.');
    const accepted=files.filter(({file,path})=>!['dataset.index.json','.annotation_config.json','.annotation_state.json'].includes(path.split('/').pop()) && /\.(jpe?g|png|webp|bmp|gif|tiff?|avif|hei[cf]|ppm|pgm|pnm|tga|ico|txt|md|csv|mp4|webm|mov|mkv|wav|mp3|ogg|flac|m4a|json|mimir-meta)$/i.test(path || file.name));
    if(!accepted.some(({file,path})=>/\.(jpe?g|png|webp|bmp|gif|tiff?|avif|hei[cf]|ppm|pgm|pnm|tga|ico|txt|md|csv|mp4|webm|mov|mkv|wav|mp3|ogg|flac|m4a)$/i.test(path || file.name)))throw new Error('Aucun média compatible dans la sélection.');
    const incompatible=accepted.filter(({path})=>{const kind=importMediaKind(path);return kind && dataset_type!=='mixed' && kind!==dataset_type;});
    if(incompatible.length)throw new Error(`Fichiers incompatibles avec le type choisi : ${incompatible.map(({path})=>path).join(', ')}`);
    let root;
    if(pendingCreation?.parent===parent && pendingCreation.name===name && pendingCreation.dataset_type===dataset_type && pendingCreation.image_format===image_format) root=pendingCreation.root;
    else {
      const created=await api('create',{parent,name,dataset_type,image_format});
      root=created.root;pendingCreation={parent,name,root,dataset_type,image_format};
    }
    $('root').value=root;
    const failures=[];let imported=0,skipped=0,metadataImported=0;
    $('import-progress').hidden=false;$('import-progress').max=accepted.length;$('import-progress').value=0;
    $('create-submit').disabled=true;
    try {
      for(let i=0;i<accepted.length;i++) {
        const {file,path}=accepted[i];$('import-status').textContent=`Import ${i+1}/${accepted.length} · ${path}`;
        try {
          const result=await uploadImage(file,importPathForFile(path),root);
          if(/\.(jpe?g|png|webp|bmp|gif|tiff?|avif|hei[cf]|ppm|pgm|pnm|tga|ico|txt|md|csv|mp4|webm|mov|mkv|wav|mp3|ogg|flac|m4a)$/i.test(path)) {
            if(result.skipped)skipped++;else imported++;
          } else if(!result.skipped)metadataImported++;
        } catch(error) { failures.push(`${path} : ${error.message}`); }
        $('import-progress').value=i+1;
      }
    } finally { $('create-submit').disabled=false; }
    const next=await api('scan',{root}),rootChanged=dataset?.root!==next.root;
    dataset=next;index=-1;annotation=null;dirty=false;
    if(rootChanged){datasetBrowserState.folder='';datasetBrowserState.query='';datasetBrowserState.kind='';datasetBrowserState.page=0;$('dataset-search').value='';$('dataset-kind').value='';}
    renderDatasetBrowser();updatePageTitle();
    await prepareMaskBoxes(next);
    $('workspace').hidden=true;img.removeAttribute('src');
    $('warnings').hidden=!next.warnings.length && !next.repairs.length;$('warnings').querySelector('pre').textContent=[...next.repairs.map(v=>'Réparé : '+v), ...next.warnings].join('\n');
    if(next.images.length){await load(next.resume_index);selectWorkspacePage('files');setDatasetSetupVisible(false);}
    if(!failures.length) {
      pendingCreation=null;$('import-files').value='';$('import-folder').value='';
    }
    const summary=`Dataset créé · ${imported} média(s) importé(s)${metadataImported?` · ${metadataImported} fichier(s) de métadonnées importé(s)`:''}${skipped?` · ${skipped} média(s) déjà identique(s) ignoré(s)`:''} · ${next.images.length} média(s) prêt(s)${next.index?.written?' · index Mímir créé':''}.`;
    $('import-status').textContent=failures.length?`${failures.length} échec(s)`:summary;
    message(failures.length?`${summary}\n${failures.join('\n')}`:summary,failures.length>0);
    status(next.images.length?'Dataset prêt':'Aucun média importé');
    if(next.images.length)progress();
  });
}
function renderRecords() {
  const ids = annotation.entities.map(e => e.id);
  for (const kind of ['attributes','relations']) {
    $(kind).replaceChildren();
    annotation[kind].forEach((record, i) => {
      const row = document.createElement('div'); row.className = 'record';
      if (kind === 'attributes') row.append(select(record.entity, ids, v => { record.entity = v; }, 'Entité'), input(record.property, v => { record.property = v; }, 'Propriété'), input(record.value, v => { record.value = v; }, 'Valeur'));
      else row.append(select(record.subject, ids, v => { record.subject = v; }, 'Sujet'), input(record.predicate, v => { record.predicate = v; }, 'Relation (near, on…)'), select(record.object, ids, v => { record.object = v; }, 'Objet'));
      row.append(button('×', () => { annotation[kind].splice(i,1); changed(); renderRecords(); })); $(kind).append(row);
    });
  }
}
const fields = {
  caption: ['captions','primary'], 'character-species':['character','species'], 'character-locomotion':['character','locomotion_category'], 'character-anatomy':['character','anatomy'], 'light-description':['lighting','description'], 'light-source':['lighting','source'], 'light-target':['lighting','target'], composition:['composition','description'], 'caption-verified':['quality','caption_verified'], 'relations-verified':['quality','relations_verified']
};
for (const [id, [group, key]] of Object.entries(fields)) $(id).addEventListener('input', () => { if (!annotation || busy) return; annotation[group][key] = $(id).type === 'checkbox' ? $(id).checked : $(id).value; changed(); });
function updateRecognizedIdentity() {
  if(!annotation || busy)return;
  const name=$('identity-name').value.trim(),work=$('identity-work').value.trim(),before=JSON.stringify(annotation.identity ?? null);
  if(name || work)annotation.identity={name,...(work?{work}:{})};
  else delete annotation.identity;
  if(before!==JSON.stringify(annotation.identity ?? null))changed();
}
for(const id of ['identity-name','identity-work'])$(id).addEventListener('input',updateRecognizedIdentity);
$('alternatives').oninput = () => { if (!annotation || busy) return; annotation.captions.alternatives = $('alternatives').value.split('\n').filter(v => v.trim()); changed(); };
function renderForm() {
  for (const [id, [group, key]] of Object.entries(fields)) {
    if (!annotation[group])annotation[group]={};
    if ($(id).type === 'checkbox') $(id).checked = !!annotation[group][key]; else $(id).value = annotation[group][key] || '';
  }
  $('identity-name').value=annotation.identity?.name || '';$('identity-work').value=annotation.identity?.work || '';
  $('alternatives').value = annotation.captions.alternatives.join('\n'); renderEntities(); renderRecords();
}
async function load(i) {
  if (i < 0 || i >= dataset.images.length) return;
  const relative = dataset.images[i], result = await api('load', {image:relative});
  if(overlayRoot!==dataset.root){
    overlayRoot=dataset.root;let saved=[];const key='mimir-track-colors:'+overlayRoot;
    try{saved=JSON.parse(localStorage.getItem(key) || '[]');}catch{}
    identityColor=AnnotationOverlays.palette(saved,entries=>{try{localStorage.setItem(key,JSON.stringify(entries));}catch{}});
  }
  for(const id of [...new Set([...(dataset.identities || []).map(v=>v.id),...result.annotation.entities.filter(e=>e.track?.id).map(e=>e.track.id)])].sort())identityColor(id);
  hiddenEntities.clear();
  index = i; annotation = result.annotation; revision = result.revision; dirty = false; selected = -1; forceDraw = false; forceMask = null; skeletonTarget = null; focusedLink = null; gesture = null;
  for(const entity of annotation.entities)if(entity.mask?.type==='polygon' && Array.isArray(entity.mask.points) && entity.mask.points.length>=3)entity.bbox=maskBounds(entity.mask.points);
  annotationUndo=[];annotationRedo=[];savedAnnotationSnapshot=JSON.stringify(annotation);annotationSnapshot=savedAnnotationSnapshot;
  let masksAdded=false;
  for(const mask of importedMasks[relative] || []) {
    if(annotation.entities.some(entity=>entity.mask_source===mask.source))continue;
    let n=1;while(annotation.entities.some(entity=>entity.id===`mask_${n}`))n++;
    const label=dataset.class_names?.[0] || 'Masque';
    annotation.entities.push({id:`mask_${n}`,phrase:label,role:'object',bbox:mask.bbox,class_id:0,mask_source:mask.source});
    if(!annotation.captions.primary.trim())annotation.captions.primary=`Zone annotée : ${label}.`;
    masksAdded=true;
  }
  $('workspace').hidden = false; $('filename').textContent = relative; message(); renderForm(); progress(); renderDatasetBrowser();updatePageTitle(relative);
  if(masksAdded)changed();else updateHistoryButtons();
  status(dirty ? 'Masques importés · non sauvegardés' : result.exists ? 'Annotation existante' : 'Préremplissage à vérifier · non sauvegardé');
  showMedia(relative, result.media);
  renderSegments();
  try { dataset.state = (await api('state', {image:relative})).state; progress(); } catch (e) { message(`Image chargée ; historique non enregistré : ${e.message}`,true); }
}
async function save() {
  if (!annotation) return;
  const savedImage=dataset.images[index];
  const result = await api('save', {image:savedImage, annotation, revision});
  revision = result.revision;
  if (result.state) dataset.state = result.state;
  if (!dataset.annotated.includes(savedImage)) dataset.annotated.push(savedImage);
  dirty = false;savedAnnotationSnapshot=annotationSnapshot=JSON.stringify(annotation); status('Annotation sauvegardée'); progress();updateHistoryButtons();
  let warning=result.warning || '';
  try {
    const refreshed=await api('scan',{root:dataset.root,refresh_index:!result.index?.written});
    const savedIndex=refreshed.images.indexOf(savedImage);
    if(savedIndex<0) throw new Error('L’image sauvegardée ne figure plus dans le dataset.');
    dataset=refreshed;index=savedIndex;renderDatasetBrowser();updatePageTitle(savedImage);
  } catch(e) {
    warning=[warning,`Liste des identités non actualisée : ${e.message}`].filter(Boolean).join('\n');
  }
  renderIdentityChoices();
  message(warning || 'JSON enregistré à côté de l’image.', Boolean(warning));
  progress();
}
function navigate(i,page=null) { run(async () => { if (discard()) { await load(i); if(page)selectWorkspacePage(page); } }); }
async function showScannedDataset(next,preferredImage=null) {
  const rootChanged=dataset?.root!==next.root;
  setDatasetSetupVisible(true);
  dataset = next; index = -1; annotation = null; dirty = false; $('workspace').hidden = true; img.removeAttribute('src');
  if(rootChanged){datasetBrowserState.folder='';datasetBrowserState.query='';datasetBrowserState.kind='';datasetBrowserState.page=0;$('dataset-search').value='';$('dataset-kind').value='';}
  annotationUndo=[];annotationRedo=[];annotationSnapshot='';savedAnnotationSnapshot='';updateHistoryButtons();renderDatasetBrowser();updatePageTitle();
  try { localStorage.setItem('lumen-annotation-root', next.root); } catch (_) { /* Storage may be disabled. */ }
  $('root').value = next.root; $('warnings').hidden = !next.warnings.length && !next.repairs.length; $('warnings').querySelector('pre').textContent = [...next.repairs.map(v=>'Réparé : '+v), ...next.warnings].join('\n');
  await prepareMaskBoxes(next);
  if (!next.images.length) { status('Aucun média'); message('Aucun média compatible dans ce dossier.'); return; }
  const preferred=preferredImage===null?-1:next.images.indexOf(preferredImage);
  await load(preferred>=0?preferred:next.resume_index);
  selectWorkspacePage('files');
  setDatasetSetupVisible(false);
}
$('open').onsubmit = event => { event.preventDefault(); run(async () => {
  if (!discard()) return;
  await showScannedDataset(await api('scan', {root:$('root').value}));
}); };
function updatePngButton() {
  const ready=Boolean(dataset && $('root').value.trim()===dataset.root);
  $('convert-png').disabled=busy || !ready;
  $('convert-png').title=ready?'Convertir les images du dataset ouvert en PNG':'Ouvrez ce dossier pour convertir ses images en PNG';
}
function renderPngProgress(job,phase='running',current='') {
  const panel=$('png-conversion'),bar=$('png-conversion-progress');panel.hidden=false;panel.dataset.state=phase;
  const cancel=$('png-conversion-cancel');cancel.hidden=!pngConversionRunning || ['done','error'].includes(phase);cancel.disabled=pngCancelRequested;
  if(!job){
    $('png-conversion-title').textContent='Conversion en PNG';bar.max=1;bar.removeAttribute('value');
    $('png-conversion-status').textContent='Recherche des images à convertir…';$('png-conversion-counts').textContent='';$('png-conversion-current').textContent='';$('png-conversion-preserved').hidden=true;
    panel.scrollIntoView({block:'nearest'});return;
  }
  const total=job.total,processed=job.processed,percent=total?Math.floor(processed*100/total):(job.done?100:0);
  bar.max=Math.max(1,total);bar.value=total?processed:(job.done?1:0);
  $('png-conversion-title').textContent=phase==='error'?'Conversion interrompue':job.cancelled?'Conversion arrêtée':phase==='done'?(total?'Conversion terminée':'Aucune image à convertir'):'Conversion en PNG';
  $('png-conversion-status').textContent=phase==='refreshing'?'Actualisation du dataset…':`${processed} / ${total} images traitées · ${percent} %`;
  $('png-conversion-counts').textContent=`Converties : ${job.converted} · Ignorées : ${job.skipped} · Échecs : ${job.failed}`;
  $('png-conversion-current').textContent=current || (job.current?'Dernier fichier : '+job.current:'');
  const kept=job.preserved || {},preserved=[];
  if(kept.png)preserved.push(`Déjà en PNG : ${kept.png}`);
  if(kept.masks)preserved.push(`Masques conservés : ${kept.masks}`);
  if(kept.symlinks || kept.linked_sources)preserved.push(`Images liées conservées : ${(kept.symlinks || 0)+(kept.linked_sources || 0)}`);
  $('png-conversion-preserved').hidden=!preserved.length;$('png-conversion-preserved').textContent=preserved.join(' · ');
}
async function convertPngDataset() {
  if(!dataset || !discard())return;
  const conversionRoot=dataset.root,previousImage=dataset.images[index] || null;
  let job=null;const renamed={},errors=new Set();
  pngConversionRunning=true;pngCancelRequested=false;
  $('png-conversion-errors').replaceChildren();$('png-conversion-errors').hidden=true;
  const showError=entry=>{
    const text=typeof entry==='string'?entry:(entry.source?entry.source+' : ':'')+(entry.error || entry.message || 'Conversion impossible');
    if(errors.has(text))return;errors.add(text);
    const item=document.createElement('li');item.textContent=text;$('png-conversion-errors').append(item);$('png-conversion-errors').hidden=false;
  };
  const remember=state=>{
    Object.assign(renamed,state.renamed || {});
    for(const error of state.errors || [])showError(error);
    if(state.result){
      if(state.result.status==='converted')renamed[state.result.source]=state.result.destination;
      if(state.result.error)showError(state.result);
    }
  };
  try {
    renderPngProgress(null);
    const previous=await api('convert',{action:'status'});
    // A final step may have completed while its HTTP response was lost. Keep
    // that mapping even when planning a fresh, already-empty conversion.
    Object.assign(renamed,previous.renamed || {});
    job=previous.job_id && !previous.done && !previous.cancelled?previous:await api('convert',{action:'plan'});
    remember(job);const files=job.files || [];
    renderPngProgress(job);
    while(!job.done && !pngCancelRequested){
      const file=files[job.processed],current=typeof file==='string'?file:file?.source;
      renderPngProgress(job,'running',current?'Conversion : '+current:'Conversion de l’image suivante…');
      const next=await api('convert',{action:'step',job_id:job.job_id,processed:job.processed});
      if(!next.done && next.processed<=job.processed)throw new Error('La conversion n’a pas progressé. Relancez le bouton pour reprendre.');
      job=next;remember(job);renderPngProgress(job);
    }
    if(pngCancelRequested && !job.done){job=await api('convert',{action:'cancel',job_id:job.job_id});remember(job);}
    // Recover mappings from already completed requests after a connection loss.
    const latest=await api('convert',{action:'status'});if(latest.job_id===job.job_id)remember(latest);
    renderPngProgress(job,'refreshing');
    const next=await api('scan',{root:conversionRoot});
    await showScannedDataset(next,renamed[previousImage] || previousImage);
    renderPngProgress(job,'done');
    message(job.cancelled?`Conversion arrêtée : ${job.processed} / ${job.total} images traitées.`:
      job.total?`Conversion PNG terminée : ${job.converted} convertie(s), ${job.failed} échec(s).`:'Aucune image éligible à convertir en PNG.',job.failed>0);
  }catch(error){
    renderPngProgress(job,'error');
    $('png-conversion-title').textContent='Conversion interrompue';$('png-conversion-status').textContent=error.message;
    if(!job)$('png-conversion-progress').value=0;
    message(error.message,true);
  }finally{
    pngConversionRunning=false;$('png-conversion-cancel').hidden=true;
  }
}
$('convert-png').onclick=()=>run(convertPngDataset);
$('png-conversion-cancel').onclick=()=>{
  pngCancelRequested=true;$('png-conversion-cancel').disabled=true;
  $('png-conversion-status').textContent='Arrêt demandé : l’image en cours sera terminée.';
};
$('root').addEventListener('input',updatePngButton);
updatePngButton();
$('create-form').onsubmit=createDataset;
$('browse-parent').onclick=()=>{
  const fallback=dataset?.root?.split('/').slice(0,-1).join('/') || '/';
  openDirectoryPicker($('dataset-parent').value.trim() || fallback,'parent')
    .catch(error=>message(error.message,true));
};
$('browse-root').onclick=()=>{
  openDirectoryPicker($('root').value.trim() || dataset?.root || '/','open')
    .catch(error=>message(error.message,true));
};
$('directory-select').onclick=()=>{
  const selectedPath=directoryBrowserPath;
  const mode=directoryPickerMode;
  $('directory-dialog').close();
  if(mode==='parent'){$('dataset-parent').value=selectedPath;return;}
  $('root').value=selectedPath;
  $('open').requestSubmit();
};
$('directory-cancel').onclick=()=>$('directory-dialog').close();
$('import-files').onchange=()=>{$('import-folder').value='';$('import-status').textContent=`${$('import-files').files.length} fichier(s) sélectionné(s)`;};
$('import-folder').onchange=()=>{$('import-files').value='';$('import-status').textContent=`${$('import-folder').files.length} fichier(s) sélectionné(s)`;};
try { $('root').value = localStorage.getItem('lumen-annotation-root') || ''; } catch (_) { /* Optional convenience. */ }
$('prev').onclick = () => navigate(index-1); $('next').onclick = () => navigate(index+1);
$('save').onclick = () => run(save); $('save-next').onclick = () => run(async () => { await save(); if (index+1 < dataset.images.length) await load(index+1); });
$('unannotated').onclick = () => { for (let n=1; n <= dataset.images.length; n++) { const i=(index+n)%dataset.images.length; if (!dataset.annotated.includes(dataset.images[i])) { navigate(i); return; } } message('Toutes les images sont annotées.'); };
$('last').onclick = () => { const i = dataset.images.indexOf(dataset.state.last_annotation); if (i >= 0) navigate(i); else message('Dernière annotation absente du dossier.',true); };
$('add-entity').onclick = () => { if (!busy) newEntity(); };
$('draw-track-occurrence').onclick = () => {
  if(busy)return;
  const identity=dataset?.identities.find(item=>item.id===$('track-identity').value);
  if(!identity){message('Choisissez une identité déjà annotée dans le dataset.',true);return;}
  const entity=newEntity();entity.phrase=identity.name;entity.role='primary_subject';entity.track={id:identity.id,name:identity.name};
  revealOverlay('masks',entity);forceMask={target:selected,kind:'track'};forceDraw=false;skeletonTarget=null;renderEntities();draw();
  message(`Tracez le masque de ${identity.name} (${identity.id}) dans cette image.`);
};
$('add-attribute').onclick = () => { if (busy) return; annotation.attributes.push({entity:annotation.entities[selected]?.id || annotation.entities[0]?.id || '',property:'',value:''}); changed(); renderRecords(); };
$('add-relation').onclick = () => { if (busy) return; annotation.relations.push({subject:annotation.entities[0]?.id || '',predicate:'',object:annotation.entities[1]?.id || annotation.entities[0]?.id || ''}); changed(); renderRecords(); };
$('draw').onclick = () => { revealOverlay('boxes');skeletonTarget = null;forceMask=null;forceDraw = true; selected = -1; renderEntities(); draw(); message('Glissez sur l’image pour créer une nouvelle entité.'); };
$('draw-mask').onclick = () => startMaskTrace(-1,'decor');
$('draw-mask-points').onclick = () => startMaskTrace(-1,'decor','polygon');
$('draw-ocr').onclick = () => startMaskTrace(-1,'ocr');
function removeBox() { const entity=annotation?.entities[selected];if(!busy && entity?.bbox && entityShapeVisible(entity)) { delete entity.bbox;delete entity.mask;if(entity.ocr)delete entity.ocr;if(entity.track)delete entity.track;changed();renderEntities();draw(); } }
$('remove-box').onclick = removeBox;
window.addEventListener('beforeunload', e => { if (dirty) { e.preventDefault(); e.returnValue=''; } });
function cancelCanvasTool(){cancelCanvasGesture();skeletonTarget=null;forceMask=null;forceDraw=false;draw();}
canvas.addEventListener('keydown', e => {
  if(e.key==='Escape'){e.preventDefault();cancelCanvasTool();return;}
  if(gesture?.type==='mask-polygon' && ['Delete','Backspace'].includes(e.key)) {
    e.preventDefault();if(gesture.points.length>1)gesture.points.pop();gesture.preview=gesture.points.at(-1);draw();return;
  }
  if(gesture?.type==='mask-polygon' && e.key==='Enter') {
    e.preventDefault();
    if(gesture.points.length<3){message('Ajoutez au moins trois points pour fermer le contour.',true);return;}
    finishMaskPolygon();return;
  }
  if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); removeBox(); }
});
document.addEventListener('keydown',e=>{
  // Tool buttons retain keyboard focus until the first click on the image.
  if(e.key!=='Escape' || e.defaultPrevented || e.isComposing || busy || !(gesture || skeletonTarget || forceMask || forceDraw))return;
  if(document.querySelector('dialog[open]') || e.target.closest('input,textarea,select,[contenteditable="true"]'))return;
  e.preventDefault();cancelCanvasTool();
});
// Work in the displayed image rectangle, excluding object-fit letterboxing.
function rect() {
  const w=canvas.clientWidth, h=canvas.clientHeight, ratio=img.naturalWidth/img.naturalHeight;
  if (!Number.isFinite(ratio) || !w || !h) return null;
  const iw=Math.min(w,h*ratio), ih=iw/ratio; return {x:(w-iw)/2,y:(h-ih)/2,w:iw,h:ih};
}
function point(e, clamp=true) {
  const r=rect(); if (!r) return null; const c=canvas.getBoundingClientRect(), x=(e.clientX-c.left-r.x)/r.w, y=(e.clientY-c.top-r.y)/r.h;
  if (!clamp && (x<0 || x>1 || y<0 || y>1)) return null; return [Math.max(0,Math.min(1,x)),Math.max(0,Math.min(1,y))];
}
function handles(b) { return [[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]],[(b[0]+b[2])/2,b[1]],[b[2],(b[1]+b[3])/2],[(b[0]+b[2])/2,b[3]],[b[0],(b[1]+b[3])/2]]; }
// One hit test for the action and its cursor, in the same overlay priority order.
function canvasHit(p,r) {
  if(!forceDraw && overlayVisible('skeletons'))for(let i=annotation.entities.length-1;i>=0;i--){
    const entity=annotation.entities[i];if(hiddenEntities.has(entity.id))continue;
    let hit=null,nearest=13;
    for(const candidate of [...(entity.skeleton?.points || [])].reverse()){
      if(!candidate.position)continue;
      const keys=AnnotationSkeleton.markerKind(candidate) && AnnotationSkeleton.validDirection(candidate.direction)?['from','to']:[];
      const targets=[...keys.map(key=>({position:candidate.direction[key],key})),{position:candidate.position,key:null}];
      for(const target of targets){
        const distance=Math.hypot((target.position[0]-p[0])*r.w,(target.position[1]-p[1])*r.h);
        if(distance<Math.min(nearest,target.key?7:AnnotationSkeleton.markerKind(candidate)?13:9)){hit={type:target.key?'direction':'joint',index:i,joint:candidate,key:target.key};nearest=distance;}
      }
    }
    if(hit)return hit;
  }
  if(!forceDraw)for(let i=annotation.entities.length-1;i>=0;i--){
    const entity=annotation.entities[i];
    if(entityShapeVisible(entity) && entity.mask?.type==='polygon' && pointInPolygon(p,entity.mask.points))return {type:'mask',index:i};
  }
  if(!overlayVisible('boxes'))return null;
  const entity=annotation.entities[selected];
  if(!forceDraw && entityShapeVisible(entity) && entity.bbox && !entity.mask){
    const handle=handles(entity.bbox).findIndex(h=>Math.abs(h[0]-p[0])*r.w<9 && Math.abs(h[1]-p[1])*r.h<9);
    if(handle>=0)return {type:'resize',index:selected,handle};
  }
  if(!forceDraw)for(let i=annotation.entities.length-1;i>=0;i--){
    const entity=annotation.entities[i],b=entity.bbox;
    if(entityShapeVisible(entity) && !entity.mask && b && p[0]>=b[0] && p[0]<=b[2] && p[1]>=b[1] && p[1]<=b[3])return {type:'move',index:i};
  }
  return {type:'new'};
}
function updateCanvasCursor() {
  const enabled=Boolean(annotation && !$('stage').hidden && img.complete && img.naturalWidth>0 && overlayVisible('all'));
  const p=cursorPointer && point(cursorPointer,false),r=rect();
  const target=skeletonTarget && overlayVisible('skeletons') && !hiddenEntities.has(skeletonTarget.entity.id)?{...skeletonTarget,marker:AnnotationSkeleton.markerKind(skeletonTarget.joint)}:null;
  const mask=forceMask && overlayVisible('masks')?forceMask:gesture?.type==='mask-polygon'?gesture:null;
  const hit=enabled && p && !gesture && !target && !mask && !forceDraw?canvasHit(p,r):null;
  const key=AnnotationCursors.resolve({enabled,busy,inside:!cursorPointer || Boolean(p),gesture,mask,target,forceDraw,hit,boxes:overlayVisible('boxes')});
  const appearance=AnnotationCursors.appearance(key);
  const label=appearance.label+(target && ['joint','hand','foot'].includes(key)?' · '+target.joint.name:'');
  if(canvas.dataset.cursor!==key){canvas.dataset.cursor=key;canvas.style.cursor=appearance.cursor;}
  if(canvas.title!==label){canvas.title=label;canvas.setAttribute('aria-description',label);}
  const hint=$('cursor-hint');
  hint.hidden=!(enabled && !busy && appearance.drawing && cursorPointer && p);
  if(!hint.hidden){
    if(hint.textContent!==label)hint.textContent=label;
    // Avoid layout reads or canvas repaints on ordinary pointer hover.
    const x=cursorPointer.clientX,y=cursorPointer.clientY;
    hint.style.left=Math.max(8,x>innerWidth-300?x-290:x+18)+'px';
    hint.style.top=Math.max(8,Math.min(y+22,innerHeight-32))+'px';
  }
}
function rememberCanvasPointer(e){cursorPointer=e.pointerType==='touch'?null:{clientX:e.clientX,clientY:e.clientY};}
canvas.onpointerenter=e=>{rememberCanvasPointer(e);updateCanvasCursor();};
canvas.onpointerleave=()=>{cursorPointer=null;updateCanvasCursor();};
// Scrolling can move the image away from a stationary pointer.
window.addEventListener('scroll',()=>{
  if(cursorPointer && !gesture && document.elementFromPoint(cursorPointer.clientX,cursorPointer.clientY)!==canvas)cursorPointer=null;
  updateCanvasCursor();
},true);
function updateLinkSimulation() {
  const enabled=$('simulate-links').checked;
  const tolerance=Number($('link-tolerance').value);
  if(!Number.isFinite(tolerance) || tolerance<0 || tolerance>10 || $('link-tolerance').value==='') {
    linkResults=[];$('link-results').textContent='La tolérance doit être entre 0 et 10 %.';linkResultsSignature='';return;
  }
  linkResults=enabled && annotation ? SkeletonLinks.assess(annotation,img.naturalWidth,img.naturalHeight,tolerance/100) : [];
  const signature=JSON.stringify([enabled,linkResults]);if(signature===linkResultsSignature)return;linkResultsSignature=signature;
  $('link-results').replaceChildren();if(!enabled)return;
  const labels={plausible:'Plausible',ambiguous:'Ambigu',misplaced:'À corriger',unknown:'Non vérifiable'};
  const summary=document.createElement('p');summary.textContent=linkResults.length ? Object.entries(labels).map(([key,name])=>`${name} : ${linkResults.filter(r=>r.status===key).length}`).join(' · ') : 'Aucune attache à vérifier. Ajoutez un squelette et liez ses points à des entités.';$('link-results').append(summary);
  for(const result of linkResults) {
    const row=document.createElement('div');row.className=`link-result ${result.status}`;
    const text=document.createElement('p');text.textContent=`${labels[result.status]} · ${result.owner} / ${result.point} → ${result.target}${result.implicit?' (propriétaire)':''} : ${result.reason}`;row.append(text);
    row.append(button('Voir cette attache',()=>{focusedLink={owner:result.owner,point:result.point,target:result.target};selected=annotation.entities.findIndex(e=>e.id===result.owner);renderEntities();draw();canvas.scrollIntoView({block:'center',behavior:'smooth'});}));
    if(result.suggestion && !result.implicit)row.append(button(`Remplacer par ${result.suggestion}`,()=>{
      if(busy)return;
      const owner=annotation.entities.find(e=>e.id===result.owner),point=owner?.skeleton?.points.find(p=>p.name===result.point);
      if(!point)return;
      point.entities=[...new Set(point.entities.map(id=>id===result.target?result.suggestion:id))];focusedLink=null;changed();renderEntities();draw();
    }));$('link-results').append(row);
  }
}
$('simulate-links').onchange=()=>{focusedLink=null;draw();};
$('link-tolerance').oninput=()=>draw();
function drawLinkSimulation(r) {
  for(const result of linkResults) {
    if(hiddenEntities.has(result.owner) || hiddenEntities.has(result.target))continue;
    if(!result.position || !result.endpoint)continue;
    const target=annotation.entities.find(e=>e.id===result.target);if(!target?.bbox)continue;
    const focused=focusedLink && ['owner','point','target'].every(key=>focusedLink[key]===result[key]);
    ctx.save();ctx.strokeStyle=ctx.fillStyle=SkeletonLinks.colors[result.status];ctx.lineWidth=focused?4:2;ctx.setLineDash([6,4]);
    const b=target.bbox;ctx.strokeRect(r.x+b[0]*r.w,r.y+b[1]*r.h,(b[2]-b[0])*r.w,(b[3]-b[1])*r.h);
    const [x,y]=result.position,[tx,ty]=result.endpoint;
    ctx.beginPath();ctx.moveTo(r.x+x*r.w,r.y+y*r.h);ctx.lineTo(r.x+tx*r.w,r.y+ty*r.h);ctx.stroke();ctx.setLineDash([]);
    ctx.beginPath();ctx.arc(r.x+x*r.w,r.y+y*r.h,focused?11:8,0,2*Math.PI);ctx.stroke();
    if(focused && overlayVisible('labels')) {ctx.font='13px system-ui';ctx.fillText(`→ ${result.target}`,r.x+x*r.w+12,r.y+y*r.h+18);}ctx.restore();
  }
}
function drawOverlayLabel(text,x,y,color,r) {
  if(!overlayVisible('labels'))return;
  ctx.font='12px system-ui';const width=Math.min(r.w,ctx.measureText(text).width+10);
  x=Math.max(r.x,Math.min(r.x+r.w-width,x));y=Math.max(r.y+17,Math.min(r.y+r.h,y));
  ctx.fillStyle='#101820e8';ctx.fillRect(x,y-17,width,20);ctx.fillStyle=color;ctx.fillText(text,x+5,y-3,Math.max(1,width-10));
}
function drawRelations(r) {
  if(!overlayVisible('relations'))return;
  for(const path of AnnotationOverlays.relationPaths(annotation.entities,annotation.relations,r,e=>!hiddenEntities.has(e.id))) {
    const {start,end,control,label}=path,color=entityColor(path.subject);
    ctx.strokeStyle=ctx.fillStyle=color;ctx.lineWidth=2;ctx.setLineDash([]);
    ctx.beginPath();ctx.moveTo(start.x,start.y);ctx.quadraticCurveTo(control.x,control.y,end.x,end.y);ctx.stroke();
    const angle=Math.atan2(end.y-control.y,end.x-control.x),length=10;
    ctx.beginPath();ctx.moveTo(end.x,end.y);ctx.lineTo(end.x-length*Math.cos(angle-.45),end.y-length*Math.sin(angle-.45));ctx.lineTo(end.x-length*Math.cos(angle+.45),end.y-length*Math.sin(angle+.45));ctx.closePath();ctx.fill();
    drawOverlayLabel(path.text,label.x,label.y,color,r);
  }
}
function restoreDirection(joint,direction) {
  if(direction)joint.direction=AnnotationSkeleton.copyDirection(direction);else delete joint.direction;
}
function cancelCanvasGesture() {
  if(gesture?.type==='joint') {gesture.joint.position=[...gesture.initial];restoreDirection(gesture.joint,gesture.initialDirection);}
  else if(gesture?.type==='direction')restoreDirection(gesture.joint,gesture.initialDirection);
  else if(gesture && ['move','resize'].includes(gesture.type))annotation.entities[selected].bbox=gesture.initial;
  gesture=null;
}
function moveSkeletonPoint(joint,p,initial=joint.position,direction=joint.direction) {
  const result=AnnotationSkeleton.translatedGeometry(initial,direction,p);
  joint.position=result.position;restoreDirection(joint,result.direction);
}
function beginDirection(entity,joint) {
  if(!joint.position){message('Placez d’abord le point de la main ou du pied.',true);return;}
  cancelCanvasGesture();forceMask=null;forceDraw=false;revealOverlay('skeletons',entity);
  skeletonTarget={entity,joint,direction:true};canvas.focus();
  const hand=AnnotationSkeleton.markerKind(joint)==='hand';
  message(hand?'Direction de la main : cliquez au poignet, puis vers le bout des doigts. Échap pour annuler.':'Direction du pied : cliquez au talon, puis vers les orteils. Échap pour annuler.');draw();
}
function drawDirectionArrow(geometry,color,preview=false) {
  const {from,to,angle}=geometry,length=Math.hypot(to[0]-from[0],to[1]-from[1]);
  ctx.save();ctx.strokeStyle=ctx.fillStyle=color;ctx.lineWidth=2.2;ctx.setLineDash(preview?[4,3]:[]);
  ctx.beginPath();ctx.moveTo(...from);ctx.lineTo(...to);ctx.stroke();ctx.setLineDash([]);
  const size=Math.min(10,Math.max(3,length*.35));
  ctx.beginPath();ctx.moveTo(...to);ctx.lineTo(to[0]-size*Math.cos(angle-.45),to[1]-size*Math.sin(angle-.45));ctx.lineTo(to[0]-size*Math.cos(angle+.45),to[1]-size*Math.sin(angle+.45));ctx.closePath();ctx.fill();
  ctx.fillRect(from[0]-3,from[1]-3,6,6);ctx.strokeStyle='#ffffff';ctx.strokeRect(from[0]-3,from[1]-3,6,6);
  ctx.beginPath();ctx.arc(to[0],to[1],3,0,Math.PI*2);ctx.stroke();ctx.restore();
}
function drawSkeletonMarker(joint,x,y,r,color) {
  const kind=AnnotationSkeleton.markerKind(joint),direction=kind?AnnotationSkeleton.directionGeometry(joint,r):null;
  if(direction)drawDirectionArrow(direction,color);
  ctx.save();ctx.translate(x,y);ctx.rotate(direction?.angle || 0);ctx.lineWidth=1.6;ctx.strokeStyle='#101820';ctx.fillStyle=color;
  ctx.beginPath();
  if(kind==='hand') {ctx.rect(-5,-5,9,10);ctx.fill();ctx.stroke();ctx.strokeStyle=color;ctx.lineWidth=2;for(const y of [-4,-1,2,5]){ctx.beginPath();ctx.moveTo(4,y);ctx.lineTo(10,y);ctx.stroke();}ctx.beginPath();ctx.moveTo(-1,5);ctx.lineTo(3,9);ctx.stroke();}
  else if(kind==='foot') {ctx.moveTo(-8,-3);ctx.lineTo(-8,3);ctx.quadraticCurveTo(-2,5,5,4);ctx.quadraticCurveTo(12,3,10,-2);ctx.quadraticCurveTo(8,-6,2,-5);ctx.closePath();ctx.fill();ctx.stroke();ctx.beginPath();ctx.moveTo(-5,-3);ctx.lineTo(-5,3);ctx.stroke();}
  else {ctx.arc(0,0,5,0,Math.PI*2);ctx.fill();ctx.stroke();}
  ctx.restore();return kind;
}
function draw() {
  updateCanvasCursor();updateLinkSimulation();updateOverlayLegend();
  const dpr=window.devicePixelRatio || 1; const width=Math.round(canvas.clientWidth*dpr), height=Math.round(canvas.clientHeight*dpr);
  if(canvas.width!==width || canvas.height!==height) {canvas.width=width;canvas.height=height;}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
  const r=rect();if(!r || !annotation || !overlayVisible('all'))return;
  ctx.save();ctx.beginPath();ctx.rect(r.x,r.y,r.w,r.h);ctx.clip();
  annotation.entities.forEach((entity,i)=>{
    if(!entityShapeVisible(entity))return;
    const b=AnnotationOverlays.bounds(entity);if(!b)return;
    const color=entityColor(entity),x=r.x+b[0]*r.w,y=r.y+b[1]*r.h,points=entity.mask?.points;
    ctx.strokeStyle=ctx.fillStyle=color;ctx.lineWidth=i===selected?3.5:2;ctx.setLineDash([]);
    ctx.beginPath();
    if(points?.length>=3){points.forEach((p,j)=>j?ctx.lineTo(r.x+p[0]*r.w,r.y+p[1]*r.h):ctx.moveTo(r.x+p[0]*r.w,r.y+p[1]*r.h));ctx.closePath();}
    else ctx.rect(x,y,(b[2]-b[0])*r.w,(b[3]-b[1])*r.h);
    ctx.save();ctx.globalAlpha=i===selected?.24:.12;ctx.fill();ctx.restore();ctx.stroke();
    // The inner dashed outline also shows the role of a tracked identity.
    if(entity.track?.id){ctx.save();ctx.strokeStyle=AnnotationOverlays.roleColor(entity.role);ctx.lineWidth=1;ctx.setLineDash([4,4]);ctx.stroke();ctx.restore();}
    drawOverlayLabel(`${entity.track?.name || entity.id} · ${entity.role}`,x,y,color,r);
    if(i===selected){ctx.fillStyle=color;ctx.strokeStyle='#ffffff';ctx.lineWidth=1;for(const [hx,hy] of points || handles(b)){ctx.fillRect(r.x+hx*r.w-3,r.y+hy*r.h-3,6,6);ctx.strokeRect(r.x+hx*r.w-3,r.y+hy*r.h-3,6,6);}}
  });
  if(overlayVisible('faces'))annotation.entities.forEach(entity=>{
    if(hiddenEntities.has(entity.id))return;
    for(const mesh of AnnotationSkeleton.faceMeshes(entity.skeleton)) {
      for(const triangle of mesh.triangles) {
        ctx.save();ctx.setLineDash([]);ctx.lineWidth=1.2;
        ctx.strokeStyle=ctx.fillStyle=mesh.folded?'#ffb347':entityColor(entity);
        ctx.beginPath();triangle.vertices.forEach(([x,y],i)=>i?ctx.lineTo(r.x+x*r.w,r.y+y*r.h):ctx.moveTo(r.x+x*r.w,r.y+y*r.h));
        ctx.closePath();ctx.globalAlpha=.14;ctx.fill();ctx.globalAlpha=.85;ctx.stroke();ctx.restore();
      }
    }
  });
  if(overlayVisible('skeletons'))annotation.entities.forEach(entity=>{
    if(hiddenEntities.has(entity.id))return;
    const points=entity.skeleton?.points || [];ctx.lineWidth=2;ctx.strokeStyle=ctx.fillStyle=entityColor(entity);ctx.setLineDash([]);
    for(const edge of entity.skeleton?.edges || []){
      const a=points.find(p=>p.name===edge.from)?.position,b=points.find(p=>p.name===edge.to)?.position;
      if(a && b){ctx.beginPath();ctx.moveTo(r.x+a[0]*r.w,r.y+a[1]*r.h);ctx.lineTo(r.x+b[0]*r.w,r.y+b[1]*r.h);ctx.stroke();if(edge.label)drawOverlayLabel(edge.label,r.x+(a[0]+b[0])/2*r.w,r.y+(a[1]+b[1])/2*r.h,entityColor(entity),r);}
    }
    for(const joint of points){
      if(!joint.position)continue;const color=AnnotationOverlays.roleColor(jointRole(joint));ctx.strokeStyle=ctx.fillStyle=color;
      for(const id of joint.entities || []){
        const target=annotation.entities.find(e=>e.id===id),b=AnnotationOverlays.bounds(target);if(!b || target===entity || hiddenEntities.has(id))continue;
        ctx.save();ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(r.x+joint.position[0]*r.w,r.y+joint.position[1]*r.h);ctx.lineTo(r.x+(b[0]+b[2])/2*r.w,r.y+(b[1]+b[3])/2*r.h);ctx.stroke();ctx.restore();
      }
      const [x,y]=joint.position,parent=points.find(p=>p.name===joint.parent);
      if(parent?.position){ctx.beginPath();ctx.moveTo(r.x+x*r.w,r.y+y*r.h);ctx.lineTo(r.x+parent.position[0]*r.w,r.y+parent.position[1]*r.h);ctx.stroke();}
      const kind=drawSkeletonMarker(joint,r.x+x*r.w,r.y+y*r.h,r,color),stance=AnnotationSkeleton.stanceLabel(joint);
      drawOverlayLabel(joint.name+(stance?' · '+stance:''),r.x+x*r.w+(kind?18:8),r.y+y*r.h-6,color,r);
    }
  });
  if(skeletonTarget?.direction && skeletonTarget.from && overlayVisible('skeletons') && !hiddenEntities.has(skeletonTarget.entity.id)) {
    const preview={direction:{from:skeletonTarget.from,to:skeletonTarget.preview || skeletonTarget.from}};
    const geometry=AnnotationSkeleton.directionGeometry(preview,r);
    if(geometry)drawDirectionArrow(geometry,AnnotationOverlays.roleColor(jointRole(skeletonTarget.joint)),true);
    else {ctx.fillStyle='#ffffff';ctx.fillRect(r.x+skeletonTarget.from[0]*r.w-3,r.y+skeletonTarget.from[1]*r.h-3,6,6);}
  }
  drawRelations(r);
  if(overlayVisible('skeletons'))drawLinkSimulation(r);
  if(gesture?.type==='new' && overlayVisible('boxes')){const [x,y]=gesture.start,[xx,yy]=gesture.end;ctx.strokeStyle='#ffd58a';ctx.strokeRect(r.x+x*r.w,r.y+y*r.h,(xx-x)*r.w,(yy-y)*r.h);}
  if(gesture?.type==='mask' && overlayVisible('masks')){ctx.beginPath();gesture.points.forEach((p,i)=>i?ctx.lineTo(r.x+p[0]*r.w,r.y+p[1]*r.h):ctx.moveTo(r.x+p[0]*r.w,r.y+p[1]*r.h));ctx.strokeStyle='#ffd58a';ctx.fillStyle='#ffd58a33';ctx.lineWidth=2;ctx.closePath();ctx.fill();ctx.stroke();}
  if(gesture?.type==='mask-polygon' && overlayVisible('masks')){
    const points=gesture.points;
    ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(r.x+p[0]*r.w,r.y+p[1]*r.h):ctx.moveTo(r.x+p[0]*r.w,r.y+p[1]*r.h));
    if(gesture.preview)ctx.lineTo(r.x+gesture.preview[0]*r.w,r.y+gesture.preview[1]*r.h);
    ctx.strokeStyle='#ffd58a';ctx.lineWidth=2;ctx.setLineDash([5,3]);ctx.stroke();ctx.setLineDash([]);
    for(const p of points){ctx.beginPath();ctx.arc(r.x+p[0]*r.w,r.y+p[1]*r.h,3.5,0,Math.PI*2);ctx.fillStyle='#ffd58a';ctx.fill();ctx.strokeStyle='#101820';ctx.stroke();}
  }
  ctx.restore();
}
let baseStageWidth=0,baseStageHeight=0;
function layoutStage() {
  if(!img.naturalWidth || !img.naturalHeight)return;
  const style=getComputedStyle(stage),borderX=parseFloat(style.borderLeftWidth)+parseFloat(style.borderRightWidth);
  const borderY=parseFloat(style.borderTopWidth)+parseFloat(style.borderBottomWidth);
  const width=Math.max(1,stage.offsetWidth-borderX),viewer=stage.parentElement;
  const occupied=[...viewer.children].filter(child=>child!==stage && !child.hidden).reduce((total,child)=>{
    const childStyle=getComputedStyle(child);
    return total+child.getBoundingClientRect().height+(parseFloat(childStyle.marginTop)||0)+(parseFloat(childStyle.marginBottom)||0);
  },0);
  const availableHeight=Math.max(1,viewer.clientHeight-occupied-borderY);
  const height=Math.max(1,Math.min(availableHeight,innerHeight*.72));
  baseStageWidth=width;baseStageHeight=height;
  stage.style.height=`${height+borderY}px`;
  stageContent.style.width=`${width*imageZoom}px`;stageContent.style.height=`${height*imageZoom}px`;
  stageContent.style.margin=imageZoom<1?'0 auto':'0';
  updateZoomControls();draw();
}
function updateZoomControls() {
  $('zoom-level').textContent=`${Math.round(imageZoom*100)} %`;
  $('zoom-out').disabled=imageZoom<=.5;$('zoom-in').disabled=imageZoom>=4;
}
function setImageZoom(value,clientX=null,clientY=null) {
  const next=Math.max(.5,Math.min(4,value));if(next===imageZoom || !img.naturalWidth)return;
  const bounds=stage.getBoundingClientRect(),x=clientX??bounds.left+bounds.width/2,y=clientY??bounds.top+bounds.height/2;
  const anchorX=baseStageWidth?(stage.scrollLeft+x-bounds.left)/(baseStageWidth*imageZoom):.5;
  const anchorY=baseStageHeight?(stage.scrollTop+y-bounds.top)/(baseStageHeight*imageZoom):.5;
  imageZoom=next;layoutStage();
  if(next===1){stage.scrollLeft=0;stage.scrollTop=0;}
  else {
    stage.scrollLeft=anchorX*baseStageWidth*imageZoom-(x-bounds.left);
    stage.scrollTop=anchorY*baseStageHeight*imageZoom-(y-bounds.top);
  }
}
$('zoom-in').onclick=()=>setImageZoom(imageZoom*1.25);
$('zoom-out').onclick=()=>setImageZoom(imageZoom/1.25);
$('zoom-reset').onclick=()=>setImageZoom(1);
stage.addEventListener('wheel',event=>{
  if(!event.ctrlKey)return;
  event.preventDefault();setImageZoom(imageZoom*(event.deltaY<0?1.15:1/1.15),event.clientX,event.clientY);
},{passive:false});
img.onload = () => { $('dimensions').textContent=`${img.naturalWidth} × ${img.naturalHeight}`; layoutStage(); };
img.onerror = () => { $('dimensions').textContent=''; ctx.clearRect(0,0,canvas.width,canvas.height); updateCanvasCursor(); message('Image illisible ou format non affichable par ce navigateur.',true); };
new ResizeObserver(layoutStage).observe(document.querySelector('.viewer'));
window.addEventListener('resize',layoutStage);
canvas.onpointerdown = e => {
  rememberCanvasPointer(e);
  if (busy || !annotation || !overlayVisible('all') || e.button!==0) return; const p=point(e,false), r=rect(); if(!p) return;
  canvas.focus();
  if(gesture?.type==='mask-polygon') {
    const first=gesture.points[0],last=gesture.points.at(-1);
    if(gesture.points.length>=3 && Math.hypot((p[0]-first[0])*r.w,(p[1]-first[1])*r.h)<=12) finishMaskPolygon();
    else if(Math.hypot((p[0]-last[0])*r.w,(p[1]-last[1])*r.h)>2) {gesture.points.push(p);gesture.preview=p;draw();}
    return;
  }
  if(forceMask && overlayVisible('masks')) {
    const target=forceMask;forceMask=null;
    if(target.mode==='polygon')gesture={type:'mask-polygon',points:[p],preview:p,target:target.target,kind:target.kind};
    else {canvas.setPointerCapture(e.pointerId);gesture={type:'mask',points:[p],target:target.target,kind:target.kind};}
    draw();return;
  }
  if (skeletonTarget && overlayVisible('skeletons')) {
    const {entity, joint, face} = skeletonTarget;
    if(!annotation.entities.includes(entity) || !entity.skeleton?.points.includes(joint)){skeletonTarget=null;draw();return;}
    if(skeletonTarget.direction) {
      if(!skeletonTarget.from){skeletonTarget.from=[...p];message(AnnotationSkeleton.markerKind(joint)==='hand'?'Cliquez maintenant vers le bout des doigts.':'Cliquez maintenant vers les orteils.');draw();return;}
      if(Math.hypot((p[0]-skeletonTarget.from[0])*r.w,(p[1]-skeletonTarget.from[1])*r.h)<3){message('Choisissez une extrémité distincte, à au moins 3 pixels du départ.',true);return;}
      joint.direction={...joint.direction,from:[...skeletonTarget.from],to:[...p]};skeletonTarget=null;changed();renderEntities();draw();return;
    }
    if (face) {
      const scale=.08, aspect=img.naturalWidth/img.naturalHeight;
      for (const feature of face) feature.joint.position=[Math.max(0,Math.min(1,p[0]+feature.offset[0]*scale)),Math.max(0,Math.min(1,p[1]+feature.offset[1]*scale*aspect))];
    }
    if (annotation.entities.includes(entity) && entity.skeleton?.points.includes(joint)) { moveSkeletonPoint(joint,p); changed(); renderEntities(); }
    skeletonTarget = null; draw(); return;
  }
  const hit=canvasHit(p,r);if(!hit)return;
  if(hit.type==='joint' || hit.type==='direction'){
    selected=hit.index;gesture={type:hit.type,joint:hit.joint,key:hit.key,initial:[...hit.joint.position],initialDirection:AnnotationSkeleton.copyDirection(hit.joint.direction)};
    canvas.setPointerCapture(e.pointerId);renderEntities();draw();return;
  }
  if(hit.type==='mask'){selected=hit.index;renderEntities();draw();return;}
  canvas.setPointerCapture(e.pointerId);
  if(hit.type==='resize')gesture={type:'resize',start:p,initial:[...annotation.entities[selected].bbox],handle:hit.handle};
  else if(hit.type==='move'){selected=hit.index;gesture={type:'move',start:p,initial:[...annotation.entities[selected].bbox]};renderEntities();}
  else gesture={type:'new',start:p,end:p,target:entityShapeVisible(annotation.entities[selected])?selected:-1};
  draw();
};
canvas.onpointermove = e => {
  rememberCanvasPointer(e);
  if(!gesture){updateCanvasCursor();if(skeletonTarget?.direction && skeletonTarget.from){const p=point(e);if(p){skeletonTarget.preview=p;draw();}}return;}
  const p=point(e); if(!p) return;
  if(gesture.type==='joint') moveSkeletonPoint(gesture.joint,p,gesture.initial,gesture.initialDirection);
  else if(gesture.type==='direction')gesture.joint.direction[gesture.key]=[...p];
  else if(gesture.type==='mask') {
    const last=gesture.points[gesture.points.length-1],r=rect();
    if(Math.hypot((p[0]-last[0])*r.w,(p[1]-last[1])*r.h)>=3)gesture.points.push(p);
  }
  else if(gesture.type==='mask-polygon')gesture.preview=p;
  else if(gesture.type==='new') gesture.end=p;
  else {
    const b=[...gesture.initial];
    if(gesture.type==='move') { const dx=Math.max(-b[0],Math.min(1-b[2],p[0]-gesture.start[0])),dy=Math.max(-b[1],Math.min(1-b[3],p[1]-gesture.start[1])); b[0]+=dx;b[2]+=dx;b[1]+=dy;b[3]+=dy; }
    else { const h=gesture.handle, ex=Math.min(.001,(b[2]-b[0])/2), ey=Math.min(.001,(b[3]-b[1])/2); if([0,3,7].includes(h)) b[0]=Math.min(p[0],b[2]-ex); if([1,2,5].includes(h)) b[2]=Math.max(p[0],b[0]+ex); if([0,1,4].includes(h)) b[1]=Math.min(p[1],b[3]-ey); if([2,3,6].includes(h)) b[3]=Math.max(p[1],b[1]+ey); }
    annotation.entities[selected].bbox=b;
  } draw();
};
canvas.onpointerup = e => {
  rememberCanvasPointer(e);
  if(gesture?.type==='mask-polygon'){updateCanvasCursor();return;}
  if(!gesture){updateCanvasCursor();return;} const g=gesture; gesture=null;
  if(g.type==='joint') { if(JSON.stringify(g.initial)!==JSON.stringify(g.joint.position)) changed(); renderEntities(); }
  else if(g.type==='direction') {if(!AnnotationSkeleton.validDirection(g.joint.direction))restoreDirection(g.joint,g.initialDirection);else if(JSON.stringify(g.initialDirection)!==JSON.stringify(g.joint.direction))changed();renderEntities();}
  else if(g.type==='mask') {
    const p=point(e),last=g.points[g.points.length-1],r=rect();
    if(p && Math.hypot((p[0]-last[0])*r.w,(p[1]-last[1])*r.h)>=1)g.points.push(p);
    setMask(simplifyMaskTrace(g.points,r),g.target,g.kind);
  }
  else if(g.type==='new') {
    const [x,y]=g.start,[xx,yy]=g.end, r=rect();
    if(Math.abs(xx-x)*r.w>=4 && Math.abs(yy-y)*r.h>=4) { const box=[Math.min(x,xx),Math.min(y,yy),Math.max(x,xx),Math.max(y,yy)]; if(g.target>=0) {annotation.entities[g.target].bbox=box;changed();renderEntities();} else newEntity(box); }
    forceDraw=false;
  } else if(JSON.stringify(g.initial)!==JSON.stringify(annotation.entities[selected].bbox)) {changed();renderEntities();}
  draw();
};
canvas.onpointercancel = () => {cancelCanvasGesture();draw();};
canvas.onlostpointercapture = () => {if(gesture){cancelCanvasGesture();draw();}};

function addTail(entity) {
  const skeleton = entity.skeleton ||= {name:'personnalisé',points:[]};
  const parts = ['base','segment 1','segment 2','extrémité'];
  let number = 1, names;
  do {
    const prefix = number === 1 ? 'queue' : `queue ${number}`;
    names = parts.map(part => `${prefix} · ${part}`);
    number++;
  } while (names.some(name => skeleton.points.some(point => point.name === name)));
  const anchor = skeleton.points.find(point => ['hanche','bassin','pelvis'].includes(point.name.toLowerCase()))?.name || null;
  names.forEach((name,i) => skeleton.points.push({name,parent:i ? names[i-1] : anchor,position:null}));
  selected = annotation.entities.indexOf(entity);
  skeletonTarget = null; forceDraw = false;
  changed(); renderEntities(); draw();
  message('Queue ajoutée : placez ses quatre points sur l’image. Les noms, segments et attaches restent modifiables.');
}

const jointRoles = ['point', 'tête', 'support', 'saisie', 'articulation majeure', 'détail facial'];
function jointRole(joint) {
  if (joint.role) return joint.role;
  const name=joint.name.toLowerCase();
  if (/^(tête|tete|head)(\s|$)/.test(name)) return 'tête';
  if (/^(main|hand)(\s|$)/.test(name)) return 'saisie';
  if (/^(pied|foot)(\s|$)/.test(name)) return 'support';
  if (/^(hanche|hanches|bassin|pelvis|hip|épaule|epaule|coude|poignet|genou|cheville|cou)(\s|$)/.test(name)) return 'articulation majeure';
  return 'point';
}
function placeFace(entity, head) {
  const face=AnnotationSkeleton.facialFeatures.map(([feature,part,offset])=>{
    const name=`${head.name} · ${part}`;
    let joint=entity.skeleton.points.find(p=>p.parent===head.name && (p.facial_feature===feature || (!p.facial_feature && p.name===name)));
    if(!joint) {
      let unique=name,n=2;while(entity.skeleton.points.some(p=>p.name===unique))unique=`${name} ${n++}`;
      joint={name:unique,parent:head.name,position:null,role:'détail facial'};
      entity.skeleton.points.push(joint);
    }
    joint.facial_feature=feature;
    return {joint,offset};
  });
  skeletonTarget={entity,joint:head,face};forceDraw=false;forceMask=null;gesture=null;changed();renderEntities();
  revealOverlay('faces',entity);
  updateCanvasCursor();
  message('Cliquez au centre du visage, puis ajustez les six repères. Gauche/droite désignent le personnage (placement initial de face). Le maillage suit les points, sans détecter le contour réel du visage.');
}
function renderSkeleton(entity, card) {
  const section=document.createElement('div'); section.className='skeleton';
  if(!entity.skeleton) {
    section.append(button('+ Squelette humain',()=>{
      entity.skeleton=AnnotationSkeleton.humanPreset(); changed();renderEntities();draw();
    }),button('+ Squelette personnalisé',()=>{entity.skeleton={name:'personnalisé',points:[]};changed();renderEntities();}));
  } else {
    const skeleton=entity.skeleton;
    section.append(label('Nom du squelette',input(skeleton.name,v=>{skeleton.name=v;},'Nom du squelette')));
    const guide=document.createElement('p');guide.className='hint';guide.textContent='Placez les points au centre des articulations : épaules, coudes, poignets, hanches, genoux, chevilles. Gauche/droite sont celles du personnage. Les mains et pieds désignent les extrémités. L’assistance nécessite une boîte autour du personnage.';section.append(guide);
    const missingPoints=skeleton.points.filter(point=>point.position==null);
    const poseAssist=button('Assister le positionnement',()=>run(async()=>{
      const missing=skeleton.points.filter(point=>point.position==null);
      if(!entity.bbox)throw new Error('Dessinez d’abord la boîte englobante du personnage.');
      if(!missing.length)return;
      const crop=skeletonVisionCrop(entity.bbox);
      const result=await ollamaApi('pose',{image:dataset.images[index],image_data:crop.image_data,bbox:crop.bbox,points:missing.map(point=>point.name)},'Analyse du personnage avec Ollama…');
      let placed=0;
      for(const point of missing) {
        const suggestion=result.points?.[point.name]?.position;
        if(point.position==null && Array.isArray(suggestion) && suggestion.length===2 &&
           suggestion.every(value=>Number.isFinite(value) && value>=0 && value<=1)) {
          point.position=[crop.crop.left+suggestion[0]*crop.crop.width,crop.crop.top+suggestion[1]*crop.crop.height];placed++;
        }
      }
      if(placed){revealOverlay('skeletons',entity);changed();renderEntities();draw();}
      message(placed
        ? `${placed} position(s) proposée(s). Vérifiez et ajustez chaque repère avant sauvegarde.`
        : 'Aucune position suffisamment fiable proposée ; les points existants sont restés inchangés.');
    }));
    poseAssist.disabled=!entity.bbox || missingPoints.length===0;
    section.append(poseAssist);
    if(skeleton.name==='humain')section.append(button('Compléter / corriger les articulations',()=>{
      entity.skeleton=AnnotationSkeleton.upgradeHuman(skeleton);skeletonTarget=null;changed();renderEntities();draw();
      message('Articulations complétées. Les positions existantes sont conservées : vérifiez les anciens repères « bras » / « jambe », renommés en coudes / genoux, puis placez les nouveaux points.');
    }));
    for(const mesh of AnnotationSkeleton.faceMeshes(skeleton)) {
      const status=document.createElement('p');status.className='hint';status.dataset.faceMesh=mesh.head;
      status.textContent=`${mesh.head} : maillage 2D · ${mesh.placed}/6 repères · ${mesh.triangles.length}/5 facettes. `+(mesh.folded || mesh.degenerate.length?'Géométrie à vérifier : facettes repliées ou points alignés/confondus.':'Repère visuel, pas un masque de segmentation ni une validation automatique.');section.append(status);
    }
    skeleton.points.forEach((joint,i)=>{
      const row=document.createElement('div');row.className='joint';
      row.append(label('Point nommé',input(joint.name,v=>{const old=joint.name,kind=AnnotationSkeleton.markerKind(joint);if(kind && !joint.marker)joint.marker=kind;joint.name=v;for(const p of skeleton.points) if(p.parent===old)p.parent=v;for(const edge of skeleton.edges || []) {if(edge.from===old)edge.from=v;if(edge.to===old)edge.to=v;}draw();},'tête, coude, genou…')),
        label('Relié à',select(joint.parent || '',skeleton.points.filter(p=>p!==joint).map(p=>p.name),v=>{joint.parent=v || null;draw();},'Point parent')),
        button(joint.position?'Replacer':'Placer',()=>{cancelCanvasGesture();forceMask=null;revealOverlay('skeletons',entity);skeletonTarget={entity,joint};forceDraw=false;updateCanvasCursor();message(`Cliquez sur l’image pour placer « ${joint.name} ». Puis glissez le point pour le déplacer.`);}),
        button('×',()=>{skeleton.points.splice(i,1);if(skeleton.edges)skeleton.edges=skeleton.edges.filter(edge=>edge.from!==joint.name && edge.to!==joint.name);for(const p of skeleton.points)if(p.parent===joint.name)p.parent=null;skeletonTarget=null;changed();renderEntities();draw();}));
      const role=jointRole(joint);
      row.append(label('Nature du point',select(role,jointRoles,v=>{cancelCanvasGesture();if(skeletonTarget?.joint===joint)skeletonTarget=null;joint.role=v;renderEntities();draw();},'Nature du point')));
      const marker=AnnotationSkeleton.markerKind(joint);
      row.append(label('Marquage',select(joint.marker || marker || 'point',['point','hand','foot'],v=>{cancelCanvasGesture();joint.marker=v;if(v==='point')delete joint.direction;skeletonTarget=null;changed();renderEntities();draw();},'Marquage', {point:'Point classique',hand:'Main · poignet → doigts',foot:'Pied · talon → orteils'})));
      if(marker || Object.hasOwn(joint,'stance')){
        row.append(label('Type d’appui',select(joint.stance || '', ['',...Object.keys(AnnotationSkeleton.stances)],v=>{
          if(v)joint.stance=v;else delete joint.stance;
        },'Type d’appui',{'':'Non précisé',...AnnotationSkeleton.stances})));
      }
      if(marker) {
        const directionButton=button(joint.direction?'Redéfinir la direction':'Tracer la direction',()=>beginDirection(entity,joint));directionButton.disabled=!joint.position;row.append(directionButton);
        if(joint.direction)row.append(button('Effacer la direction',()=>{cancelCanvasGesture();delete joint.direction;skeletonTarget=null;changed();renderEntities();draw();}));
        const orientation=document.createElement('small');orientation.textContent=(marker==='hand'?'Main : poignet → doigts.':'Pied : talon → orteils.')+(joint.direction?' Carré = départ ; pointe = arrivée. Glissez les deux poignées pour ajuster.':' Direction non définie ; aucun sens déduit du parent.');row.append(orientation);
      }
      if(role==='tête') row.append(button('Positionner le calque du visage',()=>{revealOverlay('skeletons',entity);placeFace(entity,joint);}));
      const description=document.createElement('small');
      description.textContent={tête:'Tête : yeux, bouche, nez et oreilles.',support:'Membre de support du personnage : associez le sol ou un élément d’appui.',saisie:'Membre de saisie : associez les objets ou éléments tenus.', 'articulation majeure':'Articulation majeure du personnage.', 'détail facial':'Détail du calque facial : position ajustable.'}[role] || '';
      row.append(colorBadge(role,AnnotationOverlays.roleColor(role)),description);
      const bindings=document.createElement('div');bindings.className='point-bindings';
      const title=document.createElement('small');title.textContent=role==='saisie'?'Objets / éléments saisis':role==='support'?'Sol / éléments de support':'Entités liées à ce point';bindings.append(title);
      for(const target of annotation.entities) {
        const checkbox=document.createElement('input');checkbox.type='checkbox';checkbox.checked=(joint.entities || []).includes(target.id);
        checkbox.onchange=()=>{joint.entities=checkbox.checked?[...new Set([...(joint.entities || []),target.id])]:(joint.entities || []).filter(id=>id!==target.id);changed();draw();};
        const l=label(target.id,checkbox);l.className='check';bindings.append(l);
      }
      row.append(bindings,button('Effacer la position',()=>{cancelCanvasGesture();joint.position=null;delete joint.direction;skeletonTarget=null;changed();renderEntities();draw();}));
      row.querySelector('input').onchange = () => renderEntities();
      const coords=document.createElement('small');coords.textContent=joint.position?joint.position.map(v=>v.toFixed(3)).join(', '):'Non placé';row.append(coords);section.append(row);
    });
    const edgeTitle=document.createElement('h3');edgeTitle.textContent='Liaisons libres entre points';section.append(edgeTitle);
    (skeleton.edges || []).forEach((edge,i)=>{
      const row=document.createElement('div');row.className='record';const names=skeleton.points.map(p=>p.name);
      row.append(select(edge.from,names,v=>{edge.from=v;draw();},'Point de départ'),input(edge.label || '',v=>{edge.label=v;draw();},'Nom de la liaison'),select(edge.to,names,v=>{edge.to=v;draw();},'Point d’arrivée'),button('×',()=>{skeleton.edges.splice(i,1);changed();renderEntities();draw();}));section.append(row);
    });
    const addEdge=button('+ Liaison libre',()=>{(skeleton.edges ||= []).push({from:skeleton.points[0].name,to:skeleton.points[1].name,label:''});changed();renderEntities();draw();});addEdge.disabled=skeleton.points.length<2;section.append(addEdge);
    section.append(button('+ Point nommé' ,()=>{let n=1;while(skeleton.points.some(p=>p.name===`point_${n}`))n++;skeleton.points.push({name:`point_${n}`,parent:null,position:null});changed();renderEntities();}),button('Supprimer le squelette',()=>{if(!confirm('Supprimer ce squelette ?'))return;delete entity.skeleton;skeletonTarget=null;changed();renderEntities();draw();}));
  }
  section.append(button('+ Queue', () => addTail(entity)));
  card.append(section);
}

function showMedia(relative, info = {kind:'image'}) {
  for (const id of ['video-preview','audio-preview']) { $(id).pause(); $(id).removeAttribute('src'); $(id).load(); $(id).hidden=true; }
  img.removeAttribute('src');
  $('stage').hidden=info.kind!=='image'; $('text-preview').hidden=info.kind!=='text'; $('annotate-selection').hidden=info.kind!=='text';
  $('temporal-editor').hidden=!['video','audio'].includes(info.kind);
  imageZoom=1;stage.scrollLeft=stage.scrollTop=0;updateZoomControls();
  $('dimensions').textContent='';
  $('media-info').textContent=[`Type : ${info.kind}`,info.width?`${info.width} × ${info.height}`:'',info.duration?`Durée : ${info.duration.toFixed(2)} s`:'',info.sample_rate?`${info.sample_rate} Hz · ${info.channels} canal(aux)`:'',info.warning || annotation.detection_warning || '',info.truncated?'Aperçu limité à 64 Kio.':'','Préremplissage automatique à vérifier avant sauvegarde.'].filter(Boolean).join(' · ');
  const url=`api/image.php?image=${encodeURIComponent(relative)}&dataset_root=${encodeURIComponent(dataset.root)}`;
  if(info.kind==='image')img.src=url;
  else if(info.kind==='text')$('text-preview').textContent=info.text;
  else {const player=$(info.kind+'-preview');player.hidden=false;player.src=url;}
}
function renderSegments() {
  $('segments').replaceChildren();
  (annotation.segments || []).forEach((segment,i)=>{
    const row=document.createElement('div');row.className='record';
    for(const key of ['start','end']) {
      const field=document.createElement('input');field.type='number';field.min='0';field.step='0.01';field.value=segment[key];field.setAttribute('aria-label',key==='start'?'Début en secondes':'Fin en secondes');
      field.oninput=()=>{segment[key]=field.valueAsNumber;changed();};row.append(field);
    }
    const text=document.createElement('textarea');text.value=segment.text;text.setAttribute('aria-label','Transcription ou description du segment');text.oninput=()=>{segment.text=text.value;changed();};
    row.append(text,button('Lire',()=>{const player=$('video-preview').hidden?$('audio-preview'):$('video-preview');player.currentTime=segment.start;player.play().catch(e=>message(e.message,true));}),button('Supprimer',()=>{annotation.segments.splice(i,1);changed();renderSegments();}));
    $('segments').append(row);
  });
}
$('annotate-selection').onclick=()=>{
  if(!annotation || busy)return;const selection=window.getSelection(),preview=$('text-preview');
  if(!selection.rangeCount || selection.isCollapsed)return;const range=selection.getRangeAt(0);
  if(!preview.contains(range.startContainer) || !preview.contains(range.endContainer)){message('Sélectionnez un passage dans le texte source.',true);return;}
  const prefix=range.cloneRange();prefix.selectNodeContents(preview);prefix.setEnd(range.startContainer,range.startOffset);
  const text=selection.toString(),start=[...prefix.toString()].length,entity=newEntity();entity.phrase=text;entity.text_span={start,end:start+[...text].length,text};renderEntities();
};
$('add-segment').onclick=()=>{if(!annotation || busy)return;const player=$('video-preview').hidden?$('audio-preview'):$('video-preview');const start=Number(player.currentTime.toFixed(2));(annotation.segments ||= []).push({start,end:start+1,text:''});changed();renderSegments();};
$('repair').onclick=()=>{ $('open').requestSubmit(); };
for(const [id,undo] of [['undo',true],['redo',false]])$(id).onclick=()=>restoreAnnotationHistory(undo);
$('cancel-ollama').onclick=()=>{
  if(!activeOllamaRequest)return;
  activeOllamaRequest.abort();$('cancel-ollama').disabled=true;
  $('ollama-progress-label').textContent='Annulation de la requête…';
};
document.addEventListener('keydown',event=>{
  if(!(event.ctrlKey||event.metaKey) || event.altKey || event.isComposing || busy ||
     event.target.closest?.('input,textarea,select,[contenteditable="true"]'))return;
  const key=event.key.toLowerCase();
  if(key==='z'){event.preventDefault();restoreAnnotationHistory(!event.shiftKey);}
  else if(key==='y'){event.preventDefault();restoreAnnotationHistory(false);}
});

function detectionOverlap(a,b) {
  if(!a?.bbox || !b?.bbox)return 0;
  const [x1,y1,x2,y2]=a.bbox,[xx1,yy1,xx2,yy2]=b.bbox;
  const intersection=Math.max(0,Math.min(x2,xx2)-Math.max(x1,xx1))*Math.max(0,Math.min(y2,yy2)-Math.max(y1,yy1));
  const areaA=Math.max(0,x2-x1)*Math.max(0,y2-y1),areaB=Math.max(0,xx2-xx1)*Math.max(0,yy2-yy1);
  return areaA+areaB>intersection?intersection/(areaA+areaB-intersection):0;
}
function sameDetectedEntity(existing,candidate) {
  const overlap=detectionOverlap(existing,candidate);
  const phrase=value=>(value || '').trim().replace(/\s+/g,' ').toLocaleLowerCase();
  return overlap>=.6 || (overlap>=.25 && phrase(existing.phrase)===phrase(candidate.phrase));
}
$('detect-media').onclick=()=>run(async()=>{
  if(!annotation)return;
  const result=await ollamaApi('detect',{image:dataset.images[index],image_data:visionDetectionPreview(),context:structuredClone(annotation)},'Analyse de l’image avec Ollama…');
  if(result.annotation.detection_failed) {
    throw new Error('Préremplissage impossible : '+(result.annotation.detection_warning || 'analyse visuelle refusée.'));
  }
  let modified=false;
  let captionRewritten=false,identificationFilled=0;
  if(!result.annotation.detection_vision_skipped && result.annotation.captions.primary?.trim()) {
    annotation.captions.primary=result.annotation.captions.primary;
    annotation.prefill_source=result.annotation.prefill_source;
    annotation.quality.caption_verified=false;
    captionRewritten=true;
    modified=true;
  }
  const identity=result.annotation.identity;
  for(const key of ['name','work']) {
    if(typeof identity?.[key]==='string' && identity[key].trim() && !annotation.identity?.[key]?.trim()) {
      annotation.identity ||= {name:''};
      annotation.identity[key]=identity[key].trim();
      identificationFilled++;
      modified=true;
    }
  }
  const character=result.annotation.character;
  if(character) {
    if(!annotation.character)annotation.character={species:'',locomotion_category:'',anatomy:''};
    for(const [sourceKey,limit] of [['species',300],['locomotion_category',300],['anatomy',1000]]) {
      if(!annotation.character[sourceKey]?.trim() && typeof character[sourceKey]==='string' && character[sourceKey].trim()) {
        annotation.character[sourceKey]=character[sourceKey].trim().slice(0,limit);
        identificationFilled++;
        modified=true;
      }
    }
  }
  for(const key of ['description','source','target']) {
    if(!annotation.lighting[key].trim() && result.annotation.lighting[key]?.trim()) {
      annotation.lighting[key]=result.annotation.lighting[key];modified=true;
    }
  }
  if(!annotation.composition.description.trim() && result.annotation.composition.description?.trim()) {
    annotation.composition.description=result.annotation.composition.description;modified=true;
  }
  let added=0,attributesAdded=0,relationsAdded=0;
  const entityMap=new Map();
  for(const candidate of result.annotation.entities) {
    const existing=annotation.entities.find(e=>sameDetectedEntity(e,candidate));
    if(existing){entityMap.set(candidate.id,existing.id);continue;}
    let n=1;while(annotation.entities.some(e=>e.id===`detected_${n}`))n++;
    const entity={...candidate,id:`detected_${n}`};
    entityMap.set(candidate.id,entity.id);annotation.entities.push(entity);added++;
  }
  for(const [kind,fields,references] of [
    ['attributes',['entity','property','value'],['entity']],
    ['relations',['subject','predicate','object'],['subject','object']]
  ]) {
    annotation[kind] ||= [];
    for(const candidate of result.annotation[kind] || []) {
      if(!fields.every(key=>typeof candidate[key]==='string' && candidate[key].trim()))continue;
      const record=Object.fromEntries(fields.map(key=>[key,references.includes(key)?entityMap.get(candidate[key].trim()):candidate[key].trim()]));
      if(references.some(key=>!record[key]))continue;
      if(annotation[kind].some(existing=>fields.every(key=>existing[key]===record[key])))continue;
      annotation[kind].push(record);
      if(kind==='attributes')attributesAdded++;else relationsAdded++;
    }
  }
  if(relationsAdded)annotation.quality.relations_verified=false;
  modified ||= added>0 || attributesAdded>0 || relationsAdded>0;
  if(modified)changed();
  renderForm();draw();
  const summary=modified?`${captionRewritten?'Description principale réécrite · ':''}${identificationFilled} champ(s) d’identification complété(s) · ${added} entité(s), ${attributesAdded} attribut(s) et ${relationsAdded} relation(s) ajouté(s). Vérifiez les suggestions avant sauvegarde.`
    :'Aucune nouvelle suggestion à appliquer.';
  message([summary,result.annotation.detection_warning].filter(Boolean).join('\n'));
});

function importMediaKind(path) {
  if(/\.(jpe?g|png|webp|bmp|gif|tiff?|avif|hei[cf]|ppm|pgm|pnm|tga|ico)$/i.test(path))return 'image';
  if(/\.(txt|md|csv)$/i.test(path))return 'text';
  if(/\.(mp4|webm|mov|mkv)$/i.test(path))return 'video';
  if(/\.(wav|mp3|ogg|flac|m4a)$/i.test(path))return 'audio';
  return null;
}
$('dataset-type').onchange=()=>{
  const kind=$('dataset-type').value;
  $('image-format-options').hidden=!['image','mixed'].includes(kind);
  if($('image-format-options').hidden)$('image-format').value='original';
  const extensions={image:'.jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff,.avif,.heic,.heif,.ppm,.pgm,.pnm,.tga,.ico',text:'.txt,.md,.csv',video:'.mp4,.webm,.mov,.mkv',audio:'.wav,.mp3,.ogg,.flac,.m4a',mixed:'.jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff,.avif,.heic,.heif,.ppm,.pgm,.pnm,.tga,.ico,.txt,.md,.csv,.mp4,.webm,.mov,.mkv,.wav,.mp3,.ogg,.flac,.m4a'};
  for(const id of ['import-files','import-folder'])$(id).accept=(extensions[kind] || extensions.mixed)+',.json,.mimir-meta';
};

const agentFields={vision_enabled:'agent-vision',ocr_enabled:'agent-ocr',pose_enabled:'agent-pose',url:'agent-url',model:'agent-model',resize_height:'agent-resize-height',context:'agent-context',timeout:'agent-timeout',temperature:'agent-temperature',system_prompt:'agent-system-prompt'};
function renderAgentModels(result, selected) {
  const names=result.models || [];
  const options=names.map(name=>new Option(name,name));
  if(selected && !names.includes(selected))options.unshift(new Option(selected+' (réglage actuel, non listé)',selected));
  if(!options.length)options.push(new Option('Aucun modèle disponible',''));
  $('agent-model').replaceChildren(...options);
  $('agent-model').value=selected || names[0] || '';
  $('agent-model-status').textContent=result.models_warning || (names.length ? `${names.length} modèle(s) disponible(s) dans Ollama.` : 'Aucun modèle installé dans Ollama.');
}
async function loadAgentSettings() {
  const result=await api('agents',{list_models:true});
  renderAgentModels(result,result.settings.model);
  if(dataset)dataset.vision_resize_height=result.settings.resize_height;
  for(const [key,id] of Object.entries(agentFields)) {
    if($(id).type==='checkbox')$(id).checked=result.settings[key];else $(id).value=result.settings[key];
  }
  $('agent-status').textContent='Réglages chargés.';
}
$('agent-model-refresh').onclick=()=>run(async()=>{
  const result=await api('agents',{list_models:true,url:$('agent-url').value});
  renderAgentModels(result,$('agent-model').value);
});
$('agent-url').onchange=()=>{ $('agent-model-status').textContent='Actualisez les modèles pour cette adresse Ollama.'; };
$('agent-save').onclick=()=>run(async()=>{
  const settings={};
  for(const [key,id] of Object.entries(agentFields)) {
    const field=$(id);
    if(!field.checkValidity())throw new Error('Valeur invalide : '+field.previousElementSibling.textContent);
    settings[key]=field.type==='checkbox'?field.checked:field.type==='number'?Number(field.value):field.value;
  }
  const result=await api('agents',{settings});
  if(dataset)dataset.vision_resize_height=result.settings.resize_height;
  $('agent-status').textContent=result.persisted ? 'Réglages appliqués et enregistrés dans dataset.index.json.' : 'Réglages appliqués en session. Ouvrez un dataset puis appliquez-les pour les conserver dans son index.';
});
$('agent-reload').onclick=()=>run(loadAgentSettings);


let batchStopped=false;
function renderBatchList() {
  const pending=dataset.images.filter(path=>!dataset.annotated.includes(path));
  const images=pending.filter(path=>dataset.media[path]?.kind==='image');
  $('batch-panel').hidden=false;
  $('batch-summary').textContent=`${pending.length} élément(s) non annoté(s), dont ${images.length} image(s) éligible(s).`;
  $('batch-items').replaceChildren(...pending.map(path=>{
    const item=document.createElement('li');item.textContent=path+(images.includes(path)?'':' · exclu : média non visuel');return item;
  }));
  $('batch-start').disabled=!images.length;
  return images;
}
$('batch-list').onclick=()=>run(async()=>{
  if(!dataset)throw new Error('Ouvrez un dataset avant de lister ses éléments.');
  const refreshed=await api('scan',{root:dataset.root,refresh_index:false});
  dataset.annotated=refreshed.annotated;dataset.media=refreshed.media;
  renderBatchList();renderDatasetBrowser();progress();
});
$('batch-stop').onclick=()=>{batchStopped=true;$('batch-stop').disabled=true;};
$('batch-start').onclick=()=>run(async()=>{
  if(!dataset)return;
  const limit=Number($('batch-limit').value);
  if(!Number.isSafeInteger(limit) || limit<1)throw new Error('Choisissez un nombre entier positif d’images par lancement.');
  const queue=renderBatchList().slice(0,limit);
  if(!queue.length)return;
  // Preserve unsaved edits and the current editor while working on other files.
  const current=dataset.images[index];
  const files=queue.filter(path=>!(dirty && path===current));
  batchStopped=false;
  $('batch-start').disabled=true;$('batch-list').disabled=true;$('batch-limit').disabled=true;
  $('batch-stop').hidden=false;$('batch-stop').disabled=false;
  $('batch-progress').max=Math.max(1,files.length);$('batch-progress').value=0;
  let saved=0,failed=0,skipped=queue.length-files.length,processed=0;
  const errors=[];const savedPaths=new Set();
  try {
    for(const image of files) {
      if(batchStopped)break;
      $('batch-status').textContent=`${processed+1} / ${files.length} : ${image}`;
      try {
        const loaded=await api('load',{image});
        if(loaded.exists){skipped++;continue;}
        const result=await ollamaApi('detect',{image,context:loaded.annotation},`Ollama ${processed+1} / ${files.length} : ${image}`);
        if(result.annotation.detection_failed || result.annotation.detection_vision_skipped || result.annotation.prefill_source!=='ollama_vision')
          throw new Error(result.annotation.detection_warning || 'Préremplissage Ollama indisponible : vérifiez la configuration vision.');
        const savedResult=await api('save',{image,annotation:result.annotation,revision:loaded.revision});
        saved++;savedPaths.add(image);
        if(!dataset.annotated.includes(image))dataset.annotated.push(image);
        if(savedResult.state)dataset.state=savedResult.state;
        if(savedResult.warning)errors.push(image+' : '+savedResult.warning);
      } catch(error) {
        if(error.name==='AbortError'){batchStopped=true;break;}
        failed++;errors.push(image+' : '+error.message);
      } finally {processed++;$('batch-progress').value=processed;}
    }
    if(savedPaths.has(current) && !dirty)await load(index);
  } finally {
    $('batch-list').disabled=false;$('batch-limit').disabled=false;$('batch-stop').hidden=true;
    renderBatchList();renderDatasetBrowser();progress();
    const summary=`${batchStopped?'Série arrêtée':'Série terminée'} : ${saved} préremplie(s), ${failed} échec(s), ${skipped} ignorée(s) (JSON existant ou modifications en cours).`;
    $('batch-status').textContent=summary;
    for(const error of errors){const item=document.createElement('li');item.textContent=error;$('batch-items').append(item);}
    message(summary,failed>0);
  }
});
