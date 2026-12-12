// Real Chrome smoke test using its DevTools protocol (no npm dependency).
const {spawn, spawnSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const net = require('node:net');
const http = require('node:http');
const sleep = ms => new Promise(r=>setTimeout(r,ms));
async function port() {const s=net.createServer();await new Promise(r=>s.listen(0,'127.0.0.1',r));const p=s.address().port;await new Promise(r=>s.close(r));return p;}
(async()=>{
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'annotator-browser-'));let php,chrome,ws,ollama;
 try {
  const source=path.join(temp,'source');fs.mkdirSync(source);fs.writeFileSync(path.join(source,'document.txt'),'Bonjour 😀 dataset.');
  fs.writeFileSync(path.join(source,'photo.png'),Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC','base64'));
  const wave=Buffer.alloc(44+32000);wave.write('RIFF');wave.writeUInt32LE(wave.length-8,4);wave.write('WAVEfmt ',8);wave.writeUInt32LE(16,16);wave.writeUInt16LE(1,20);wave.writeUInt16LE(1,22);wave.writeUInt32LE(8000,24);wave.writeUInt32LE(16000,28);wave.writeUInt16LE(2,32);wave.writeUInt16LE(16,34);wave.write('data',36);wave.writeUInt32LE(32000,40);fs.writeFileSync(path.join(source,'voice.wav'),wave);
  if(fs.existsSync('/usr/bin/ffmpeg')) {const r=spawnSync('/usr/bin/ffmpeg',['-v','error','-f','lavfi','-i','color=c=black:s=32x24:d=2','-c:v','libvpx','-y',path.join(source,'clip.webm')]);assert.equal(r.status,0);}
  ollama=http.createServer((request,response)=>{
    response.setHeader('Content-Type','application/json');
    if(request.url==='/api/tags')response.end(JSON.stringify({models:[{name:'qwen3-vl:2b'},{name:'test-model:latest'}]}));
    else {response.statusCode=404;response.end('{}');}
  });
  await new Promise(resolve=>ollama.listen(0,'127.0.0.1',resolve));
  const httpPort=await port(),debugPort=await port();fs.mkdirSync(path.join(temp,'sessions'));
  php=spawn(process.env.PHP_BIN || 'php',['-d',`session.save_path=${temp}/sessions`,'-S',`127.0.0.1:${httpPort}`,'-t',path.resolve(__dirname,'..')],{stdio:'ignore',env:{...process.env,ANNOTATOR_OLLAMA_URL:`http://127.0.0.1:${ollama.address().port}`}});
  chrome=spawn(process.env.CHROME_BIN || '/usr/bin/google-chrome',['--headless=new','--no-sandbox','--disable-gpu','--no-first-run',`--user-data-dir=${temp}/chrome`,`--remote-debugging-port=${debugPort}`],{stdio:'ignore'});
  let target;
  for(let i=0;i<100;i++){try{const res=await fetch(`http://127.0.0.1:${debugPort}/json`);target=(await res.json()).find(t=>t.type==='page');if(target)break;}catch{}await sleep(100);}
  assert.ok(target,'Chrome DevTools unavailable');ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});
  let id=0;const pending=new Map(),errors=[];
  ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails);if(m.id){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(m.error):p.resolve(m.result);}};
  const send=(method,params={})=>new Promise((resolve,reject)=>{const current=++id;pending.set(current,{resolve,reject});ws.send(JSON.stringify({id:current,method,params}));});
  const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
  const wait=async expression=>{for(let i=0;i<150;i++){if(await evaluate(expression))return;await sleep(100);}throw new Error(`Timeout: ${expression}; ${await evaluate('document.body.innerText')}`);};
  const decodedCursors=new Set();
  const assertCursor=async key=>{
    const actual=await evaluate("({key:canvas.dataset.cursor,css:getComputedStyle(canvas).cursor,hintHidden:$('cursor-hint').hidden})");
    assert.equal(actual.key,key,`Canvas cursor mode: ${JSON.stringify(actual)}`);
    const native={default:'default',wait:'wait',grab:'grab',grabbing:'grabbing',select:'pointer','resize-nwse':'nwse-resize','resize-nesw':'nesw-resize','resize-ns':'ns-resize','resize-ew':'ew-resize'};
    if(native[key])assert.equal(actual.css,native[key]);
    else {
      assert.match(actual.css,/^url\("data:image\/svg\+xml,/);assert.match(actual.css,/\) 6 6, crosshair$/);
      if(!decodedCursors.has(key)) {
        const size=await evaluate(`(async()=>{const uri=getComputedStyle(canvas).cursor.match(/url\\("([^\"]+)"\\)/)[1],bitmap=new Image();bitmap.src=uri;await bitmap.decode();return [bitmap.naturalWidth,bitmap.naturalHeight];})()`);
        assert.deepEqual(size,[32,32],key+' SVG decodes in Chrome');decodedCursors.add(key);
      }
    }
    return actual;
  };
  await send('Runtime.enable');await send('Page.navigate',{url:`http://127.0.0.1:${httpPort}`});await wait("typeof csrf !== 'undefined' && document.readyState === 'complete'");
  assert.equal(await evaluate("$('dataset-type').required && !$('dataset-type').value"),true);
  await evaluate("$('page-config').click()");
  await wait("$('agent-status').textContent==='Réglages chargés.'");
  assert.equal(await evaluate("!$('workspace').hidden && !$('configuration-page').hidden"),true);
  await evaluate("$('page-files').click()");
  assert.equal(await evaluate("$('convert-png').getClientRects().length>0 && !$('convert-png').closest('details') && $('convert-png').disabled"),true,'The PNG conversion action is visible before a dataset is opened');
  for(const width of [390,780,1280]) {
    await send('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:false});
    const bounds=await evaluate("(()=>{const button=$('convert-png');button.scrollIntoView({block:'center'});const r=button.getBoundingClientRect();return {left:r.left,right:r.right,top:r.top,bottom:r.bottom,width:innerWidth,height:innerHeight};})()");
    assert.ok(bounds.left>=0 && bounds.right<=bounds.width && bounds.top>=0 && bounds.bottom<=bounds.height,`PNG action stays within the ${width}px viewport: ${JSON.stringify(bounds)}`);
  }
  await send('Emulation.clearDeviceMetricsOverride');
  // Exercise the actual creation and multipart import interface.
  await evaluate(`$('dataset-parent').value=${JSON.stringify(temp)};$('dataset-name').value='created';$('dataset-type').value='mixed';$('dataset-type').dispatchEvent(new Event('change'));$('image-format').value='jpeg';document.querySelector('details').open=true;`);
  const doc=await send('DOM.getDocument');const fileNode=await send('DOM.querySelector',{nodeId:doc.root.nodeId,selector:'#import-files'});
  await send('DOM.setFileInputFiles',{nodeId:fileNode.nodeId,files:fs.readdirSync(source).map(f=>path.join(source,f))});
  await evaluate("$('create-form').requestSubmit()");await wait("!busy && dataset?.images.includes('document.txt')");
  assert.ok(fs.readFileSync(path.join(temp,'created','photo.jpg')).subarray(0,2).equals(Buffer.from([255,216])));
  assert.equal(JSON.parse(fs.readFileSync(path.join(temp,'created','.annotation_config.json'))).image_format,'jpeg');
  assert.equal(await evaluate("!$('filesystem-page').hidden && $('annotation-page').hidden"),true,'Filesystem opens as its own page');
  // Exercise painted overlays and their live controls on an actual image.
  await evaluate("[...$('dataset-files').querySelectorAll('button')].find(button=>button.textContent==='photo.jpg').click()");
  await wait("!busy && img.complete && img.naturalWidth>0 && !$('annotation-page').hidden");
  await evaluate("$('page-files').click()");
  assert.equal(await evaluate("!$('filesystem-page').hidden && $('annotation-page').hidden"),true);
  assert.equal(await evaluate("$('page-breadcrumb').textContent"),'MIMIR / FILESYSTEM');
  assert.equal(await evaluate('document.title'),'MIMIR / FILESYSTEM');
  await evaluate("$('page-annotation').click()");
  assert.deepEqual(await evaluate("[ $('filesystem-page').hidden, $('annotation-page').hidden ]"),[true,false]);
  assert.equal(await evaluate("!Object.hasOwn(annotation,'identity') && $('identity-name').value===''"),true,'Unrecognized identity stays empty');
  assert.equal(await evaluate('document.title'),'MIMIR / DATASET / photo.jpg');
  assert.equal(await evaluate("$('page-breadcrumb').textContent"),'MIMIR / DATASET / photo.jpg');
  assert.equal(await evaluate("document.querySelector('.page-breadcrumb img').complete && document.querySelector('.page-breadcrumb img').naturalWidth>0"),true);
  assert.equal(await evaluate("$('dataset-files').textContent.includes('photo.jpg')"),true);
  assert.equal(await evaluate("$('dataset-files').textContent.includes('À vérifier')"),true);
  for(const [width,height] of [[512,256],[1024,1024],[2040,2880],[2880,2040],[2048,2048],[4096,256],[256,4096]]) {
    const scale=Math.min(1,1024/Math.max(width,height));
    const expected=[Math.max(1,Math.round(width*scale)),Math.max(1,Math.round(height*scale))];
    const sizes=await evaluate(`(async()=>{const original=img.src,source=document.createElement('canvas');source.width=${width};source.height=${height};img.src=source.toDataURL('image/png');await img.decode();const sizes=[];for(const uri of [visionDetectionPreview(),skeletonVisionCrop([0,0,1,1]).image_data]){const preview=new Image();preview.src=uri;await preview.decode();sizes.push([preview.naturalWidth,preview.naturalHeight]);}img.src=original;await img.decode();return sizes})()`);
    assert.deepEqual(sizes,[expected,expected],`${width}x${height} detection and pose previews`);
  }
  const fitWidth=await evaluate('canvas.clientWidth');
  await evaluate("$('zoom-in').click()");
  assert.ok(await evaluate('canvas.clientWidth')>fitWidth,'image and annotation layer zoom together');
  await evaluate("$('zoom-reset').click()");
  assert.equal(await evaluate('imageZoom'),1);
  await evaluate("$('editor-tab-entities').click()");
  await evaluate("$('dataset-kind').value='audio';$('dataset-kind').dispatchEvent(new Event('change'))");
  assert.equal(await evaluate("$('dataset-files').textContent.includes('voice.wav')"),true);
  assert.equal(await evaluate("$('dataset-files').textContent.includes('photo.jpg')"),false);
  await evaluate("$('dataset-kind').value='';$('dataset-kind').dispatchEvent(new Event('change'))");
  await evaluate(`
    annotation.entities=[
      {id:'asha',phrase:'Asha',role:'primary_subject',track:{id:'asha',name:'Asha'},bbox:[.1,.15,.35,.8],mask:{type:'polygon',points:[[.1,.15],[.35,.15],[.35,.8],[.1,.8]]},skeleton:{name:'humain',points:[{name:'tête',position:[.23,.2],parent:null},{name:'main',role:'saisie',position:[.32,.4],parent:'tête'}]}},
      {id:'sam',phrase:'Sam',role:'secondary_subject',track:{id:'sam',name:'Sam'},bbox:[.65,.15,.9,.8],mask:{type:'polygon',points:[[.65,.15],[.9,.15],[.9,.8],[.65,.8]]}},
      {id:'object',phrase:'Objet',role:'object',bbox:[.43,.6,.58,.8]}
    ];annotation.relations=[{subject:'asha',predicate:'regarde',object:'sam'},{subject:'asha',predicate:'tient',object:'object'}];
    window.overlayPaint=[];const textMethod=ctx.fillText.bind(ctx),curveMethod=ctx.quadraticCurveTo.bind(ctx);
    ctx.fillText=(...args)=>{overlayPaint.push({text:args[0],color:ctx.fillStyle});textMethod(...args);};
    ctx.quadraticCurveTo=(...args)=>{overlayPaint.push({curve:args});curveMethod(...args);};
    renderForm();draw();dirty=false;
  `);
  assert.equal(await evaluate("entityColor(annotation.entities[0])!==entityColor(annotation.entities[1])"),true);
  assert.equal(await evaluate("overlayPaint.some(p=>p.text==='regarde') && overlayPaint.some(p=>p.text==='tient')"),true);
  assert.equal(await evaluate("$('overlay-legend').textContent.includes('Suivi : Asha')"),true);
  const modelBefore=await evaluate('JSON.stringify(annotation)');
  await evaluate("overlayPaint.length=0;$('overlay-relations').click()");assert.equal(await evaluate('overlayPaint.some(p=>p.curve)'),false);
  await evaluate("$('overlay-relations').click();overlayPaint.length=0;$('relations').querySelector('input').value='observe';$('relations').querySelector('input').dispatchEvent(new Event('input'))");
  assert.equal(await evaluate("overlayPaint.some(p=>p.text==='observe')"),true);
  await evaluate("$('relations').querySelector('input').value='regarde';$('relations').querySelector('input').dispatchEvent(new Event('input'));dirty=false;overlayPaint.length=0;$('overlay-labels').click()");
  assert.equal(await evaluate('overlayPaint.some(p=>p.text)'),false);
  await evaluate("$('overlay-labels').click();$('entities').querySelector('.entity-swatches input').click();overlayPaint.length=0;draw()");
  assert.equal(await evaluate('overlayPaint.some(p=>p.curve)'),false);
  await evaluate("$('entities').querySelector('.entity-swatches input').click();$('overlay-all').click()");
  assert.equal(await evaluate('ctx.getImageData(0,0,canvas.width,canvas.height).data.some(v=>v!==0)'),false);
  assert.equal(await evaluate('JSON.stringify(annotation)'),modelBefore);assert.equal(await evaluate('dirty'),false);
  await evaluate("$('overlay-all').click();$('overlay-boxes').click();$('overlay-masks').click();$('overlay-skeletons').click();$('overlay-relations').click();canvas.dispatchEvent(new PointerEvent('pointerdown',{button:0,clientX:canvas.getBoundingClientRect().x+20,clientY:canvas.getBoundingClientRect().y+20}));canvas.dispatchEvent(new KeyboardEvent('keydown',{key:'Delete',bubbles:true}))");
  assert.equal(await evaluate('JSON.stringify(annotation)'),modelBefore);
  await evaluate("for(const kind of ['boxes','masks','skeletons','relations'])if(!$('overlay-'+kind).checked)$('overlay-'+kind).click()");
  await evaluate("$('editor-tab-description').click()");
  await evaluate("$('page-config').click()");
  await wait("$('agent-status').textContent==='Réglages chargés.'");
  assert.equal(await evaluate("$('configuration-page').hidden"),false);
  assert.equal(await evaluate("$('page-breadcrumb').textContent"),'MIMIR / CONFIGURATION');
  assert.equal(await evaluate('document.title'),'MIMIR / CONFIGURATION');
  assert.equal(await evaluate("$('agent-model').tagName"),'SELECT');
  assert.deepEqual(await evaluate("Array.from($('agent-model').options,o=>o.value)"),['qwen3-vl:2b','test-model:latest']);
  assert.equal(await evaluate("$('agent-system-prompt').value.includes('Analyse attentivement') && $('agent-system-prompt').value.includes('character.anatomy')"),true);

  await evaluate("$('agent-context').value='32768';$('agent-resize-height').value='512';$('agent-model').value='test-model:latest';$('agent-system-prompt').value='Consignes système personnalisées';$('agent-pose').checked=false;$('agent-save').click()");
  await wait("!busy && $('agent-status').textContent.includes('appliqués')");
  await evaluate("$('agent-context').value='1024';$('agent-reload').click()");
  await wait('!busy');
  assert.equal(await evaluate("$('agent-context').value"),'32768');
  assert.equal(await evaluate("$('agent-model').value"),'test-model:latest');
  assert.equal(await evaluate("$('agent-system-prompt').value"),'Consignes système personnalisées');
  assert.equal(await evaluate("$('agent-pose').checked"),false);
  const savedAgents=JSON.parse(fs.readFileSync(path.join(await evaluate('dataset.root'),'dataset.index.json'),'utf8')).annotator.agent_settings;
  assert.equal(savedAgents.model,'test-model:latest');
  assert.equal(savedAgents.system_prompt,'Consignes système personnalisées');
  assert.equal(savedAgents.context,32768);
  assert.equal(savedAgents.resize_height,512);
  assert.equal(await evaluate("$('agent-resize-height').value"),'512');
  assert.equal(savedAgents.pose_enabled,false);
  for(const [width,height] of [[2040,2880],[2880,2040],[4096,256],[256,128]]) {
    const scale=Math.min(1,1024/width,512/height),expected=[Math.max(1,Math.round(width*scale)),Math.max(1,Math.round(height*scale))];
    const sizes=await evaluate(`(async()=>{const original=img.src,source=document.createElement('canvas');source.width=${width};source.height=${height};img.src=source.toDataURL();await img.decode();const sizes=[];for(const uri of [visionDetectionPreview(),skeletonVisionCrop([0,0,1,1]).image_data]){const image=new Image();image.src=uri;await image.decode();sizes.push([image.naturalWidth,image.naturalHeight]);}img.src=original;await img.decode();return sizes})()`);
    assert.deepEqual(sizes,[expected,expected],'Configured height applies to detection and pose without upscaling');
  }
  console.log('PASS: Chrome custom resize height persisted in the index, reloaded in the form and applied to detection and pose for all ratios.');
  console.log('PASS: Chrome lists Ollama models in a select, displays the actual default prefill prompt, and persists edits in the dataset index.');

  await evaluate("$('agent-pose').checked=true;$('agent-save').click()");await wait('!busy');
  await evaluate("selectWorkspacePage('annotation');selectEditorTab('description')");
  await evaluate(`
    window.detectionSnapshot={annotation:structuredClone(annotation),dirty,api};
    annotation.captions.primary='Description rédigée manuellement';
    delete annotation.identity;annotation.character={species:'',locomotion_category:'',anatomy:''};
    annotation.entities=[{id:'already_done',phrase:'Élément déjà annoté',role:'object',bbox:[.1,.1,.4,.4],custom:'keep'}];
    annotation.attributes=[{entity:'already_done',property:'état',value:'validé'}];annotation.relations=[{subject:'already_done',predicate:'chevauche',object:'already_done'}];
    annotation.lighting={description:'',source:'source déjà renseignée',target:''};annotation.composition={description:''};
    annotation.quality={caption_verified:true,relations_verified:true};dirty=false;renderForm();
    annotationSnapshot=savedAnnotationSnapshot=JSON.stringify(annotation);annotationUndo=[];annotationRedo=[];
    window.detectRequest=null;
    api=async(name,payload)=>{window.detectRequest={name,payload};return {annotation:{
      captions:{primary:'Description générée'},prefill_source:'ollama_vision',
      identity:{name:'Sakura Haruno',work:'Naruto'},
      character:{species:'humaine',locomotion_category:'bipède',anatomy:'Une tête, deux bras et deux jambes visibles.'},
      lighting:{description:'Éclairage suggéré',source:'source suggérée',target:'sujet'},
      composition:{description:'Composition suggérée'},
      entities:[
        {id:'duplicate',phrase:'Autre libellé',role:'object',bbox:[.1,.1,.4,.4]},
        {id:'new',phrase:'Nouvel élément',role:'object',bbox:[.6,.6,.8,.8]}
      ],
      attributes:[
        {entity:'duplicate',property:'couleur',value:'rouge'},
        {entity:'new',property:'forme',value:'ronde'},
        {entity:'duplicate',property:'couleur',value:'rouge'},
        {entity:'missing',property:'couleur',value:'invalide'}
      ],
      relations:[
        {subject:'duplicate',predicate:'devant',object:'new'},
        {subject:'duplicate',predicate:'devant',object:'new'},
        {subject:'duplicate',predicate:'devant',object:'missing'}
      ]
    }}};
    $('detect-media').click();
  `);
  await wait('!busy');
  assert.equal(await evaluate("detectRequest.name==='detect' && detectRequest.payload.image_data.startsWith('data:image/jpeg;base64,')"),true);
  assert.equal(await evaluate('annotation.captions.primary'),'Description générée');
  assert.equal(await evaluate("$('caption').value"),'Description générée');
  assert.equal(await evaluate('annotation.quality.caption_verified'),false);
  assert.equal(await evaluate('annotation.quality.relations_verified'),false);
  assert.deepEqual(await evaluate('annotation.attributes'),[
    {entity:'already_done',property:'état',value:'validé'},
    {entity:'already_done',property:'couleur',value:'rouge'},
    {entity:'detected_1',property:'forme',value:'ronde'}
  ]);
  assert.deepEqual(await evaluate('annotation.relations'),[
    {subject:'already_done',predicate:'chevauche',object:'already_done'},
    {subject:'already_done',predicate:'devant',object:'detected_1'}
  ]);
  assert.equal(await evaluate("$('attributes').children.length"),3);
  assert.equal(await evaluate("$('relations').children.length"),2);
  await evaluate('restoreAnnotationHistory(true)');
  assert.equal(await evaluate('annotation.captions.primary'),'Description rédigée manuellement');
  assert.equal(await evaluate('annotation.attributes.length'),1);
  await evaluate('restoreAnnotationHistory(false)');
  assert.equal(await evaluate('annotation.captions.primary'),'Description générée');
  assert.deepEqual(await evaluate('annotation.identity'),{name:'Sakura Haruno',work:'Naruto'});
  assert.equal(await evaluate("$('identity-name').value"),'Sakura Haruno');
  assert.equal(await evaluate("$('identity-work').value"),'Naruto');
  assert.deepEqual(await evaluate('annotation.character'),{species:'humaine',locomotion_category:'bipède',anatomy:'Une tête, deux bras et deux jambes visibles.'});
  assert.equal(await evaluate("$('character-species').value"),'humaine');
  assert.equal(await evaluate("$('character-locomotion').value"),'bipède');
  assert.equal(await evaluate("$('character-anatomy').value"),'Une tête, deux bras et deux jambes visibles.');
  assert.equal(await evaluate("$('message').textContent.includes('5 champ(s) d’identification complété(s)')"),true);
  await evaluate("$('character-species').value='Espèce manuelle';$('character-species').dispatchEvent(new Event('input'))");

  await evaluate("$('identity-name').value='Manual';$('identity-name').dispatchEvent(new Event('input'))");
  assert.deepEqual(await evaluate('annotation.identity'),{name:'Manual',work:'Naruto'});
  assert.equal(await evaluate('dirty'),true,'Manual identity edits mark the annotation dirty');
  await evaluate("annotation.captions.primary='Description manuelle à remplacer à nouveau';changed();$('detect-media').click()");await wait('!busy');
  assert.deepEqual(await evaluate('detectRequest.payload.context.identity'),{name:'Manual',work:'Naruto'});
  assert.equal(await evaluate('annotation.character.species'),'Espèce manuelle');
  assert.equal(await evaluate("$('character-species').value"),'Espèce manuelle');
  assert.equal(await evaluate('detectRequest.payload.context.captions.primary'),'Description manuelle à remplacer à nouveau');
  assert.equal(await evaluate('annotation.captions.primary'),'Description générée');
  assert.equal(await evaluate('annotation.attributes.length'),3,'Attributes are not duplicated on another detection');
  assert.equal(await evaluate('annotation.relations.length'),2,'Relations are not duplicated on another detection');
  assert.deepEqual(await evaluate('annotation.identity'),{name:'Manual',work:'Naruto'},'A later suggestion does not overwrite a manual identity');
  assert.deepEqual(await evaluate('annotation.entities[0]'),{id:'already_done',phrase:'Élément déjà annoté',role:'object',bbox:[.1,.1,.4,.4],custom:'keep'});
  assert.equal(await evaluate('annotation.entities.length'),2,'A matching detected box is not duplicated');
  assert.equal(await evaluate("annotation.entities[1].phrase"),'Nouvel élément');
  assert.equal(await evaluate("annotation.attributes[0].value"),'validé');
  assert.equal(await evaluate("annotation.quality.caption_verified"),false);
  assert.equal(await evaluate("annotation.lighting.description"),'Éclairage suggéré');
  assert.equal(await evaluate("annotation.lighting.source"),'source déjà renseignée');
  assert.equal(await evaluate("annotation.composition.description"),'Composition suggérée');
  await evaluate(`$('identity-name').value='';$('identity-work').value='Œuvre saisie sans personnage';$('identity-work').dispatchEvent(new Event('input'))`);
  assert.deepEqual(await evaluate('annotation.identity'),{name:'',work:'Œuvre saisie sans personnage'});
  await evaluate("$('detect-media').click()");await wait('!busy');
  assert.deepEqual(await evaluate('detectRequest.payload.context.identity'),{name:'',work:'Œuvre saisie sans personnage'});
  assert.deepEqual(await evaluate('annotation.identity'),{name:'Sakura Haruno',work:'Œuvre saisie sans personnage'});
  await evaluate(`$('identity-name').value='Personnage saisi seul';$('identity-work').value='';$('identity-name').dispatchEvent(new Event('input'))`);
  await evaluate("$('detect-media').click()");await wait('!busy');
  assert.deepEqual(await evaluate('detectRequest.payload.context.identity'),{name:'Personnage saisi seul'});
  assert.deepEqual(await evaluate('annotation.identity'),{name:'Personnage saisi seul',work:'Naruto'});
  await evaluate('annotation=detectionSnapshot.annotation;dirty=detectionSnapshot.dirty;annotationSnapshot=savedAnnotationSnapshot=JSON.stringify(annotation);annotationUndo=[];annotationRedo=[];api=detectionSnapshot.api;renderForm();selectEditorTab("entities");draw();delete window.detectionSnapshot');
  console.log('PASS: Chrome repeated description rewriting, remapped attributes/relations, deduplication, verification flags and undo/redo.');
  await evaluate(`
    window.historyBaseline=JSON.stringify(annotation);
    annotation.captions.primary='Historique à annuler';changed();
  `);
  assert.equal(await evaluate("$('undo').disabled"),false);
  await evaluate("$('undo').click()");
  assert.equal(await evaluate('JSON.stringify(annotation)'),await evaluate('historyBaseline'));
  assert.equal(await evaluate('dirty'),false,'undo returns to the saved annotation');
  await evaluate("$('redo').click()");
  assert.equal(await evaluate('annotation.captions.primary'),'Historique à annuler');
  await evaluate(`
    window.failedDetectionSnapshot={api,annotation:JSON.stringify(annotation),dirty,undo:annotationUndo.length,redo:annotationRedo.length};
    api=async()=>({annotation:{captions:{primary:'nom du fichier'},prefill_source:'filename',
      entities:[{id:'bogus',phrase:'invalide',role:'object',bbox:[0,0,1,1]}],
      detection_failed:true,detection_warning:'Ollama : request (7061 tokens) exceeds the available context size (4096 tokens), try increasing it'}});
    $('detect-media').click();
  `);
  await wait('!busy');
  assert.equal(await evaluate('JSON.stringify(annotation)'),await evaluate('failedDetectionSnapshot.annotation'));
  assert.equal(await evaluate('dirty'),await evaluate('failedDetectionSnapshot.dirty'));
  assert.equal(await evaluate('annotationUndo.length'),await evaluate('failedDetectionSnapshot.undo'));
  assert.equal(await evaluate('annotationRedo.length'),await evaluate('failedDetectionSnapshot.redo'));
  assert.equal(await evaluate("$('message').className"),'error');
  assert.equal(await evaluate("$('message').textContent.includes('7061') && !$('message').textContent.includes('réécrite')"),true);
  await evaluate('api=failedDetectionSnapshot.api;delete window.failedDetectionSnapshot');
  assert.equal(await evaluate("$('image-analysis-overlay').hidden && !$('caption').matches(':disabled')"),true);
  console.log('PASS: Chrome rejected detection preserves caption, fields, verification and undo history; no false success.');
  await evaluate(`
    annotation=JSON.parse(historyBaseline);annotationSnapshot=historyBaseline;savedAnnotationSnapshot=historyBaseline;
    annotationUndo=[];annotationRedo=[];dirty=false;renderForm();draw();updateHistoryButtons();delete window.historyBaseline;
    window.cancelSnapshot={api,annotation:JSON.stringify(annotation),tab:document.querySelector('.editor-tabs [aria-selected="true"]').id.replace('editor-tab-','')};
    api=(name,payload,{signal}={})=>new Promise((resolve,reject)=>{
      signal.addEventListener('abort',()=>reject(new DOMException('Aborted','AbortError')),{once:true});
    });
    $('detect-media').click();
  `);
  await wait("!$('ollama-progress').hidden && activeOllamaRequest");
  assert.equal(await evaluate("getComputedStyle($('ollama-progress')).display!=='none' && $('ollama-progress').querySelector('.spinner')!==null"),true);
  assert.equal(await evaluate("!$('image-analysis-overlay').hidden && $('stage').getAttribute('aria-busy')==='true'"),true);
  assert.equal(await evaluate("getComputedStyle(document.querySelector('.image-analysis-sweep')).animationName"),'image-analysis-scan');
  const scanStart=await evaluate("getComputedStyle(document.querySelector('.image-analysis-sweep')).transform");
  await sleep(100);
  assert.notEqual(await evaluate("getComputedStyle(document.querySelector('.image-analysis-sweep')).transform"),scanStart);
  for(const tab of ['description','entities','relations','context']) {
    const xy=await evaluate(`(()=>{const b=$('editor-tab-${tab}');b.scrollIntoView({block:'center'});const r=b.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2};})()`);
    await send('Input.dispatchMouseEvent',{type:'mousePressed',...xy,button:'left',clickCount:1});
    await send('Input.dispatchMouseEvent',{type:'mouseReleased',...xy,button:'left',clickCount:1});
    assert.equal(await evaluate(`$('editor-tab-${tab}').getAttribute('aria-selected')==='true' && !$('editor-panel-${tab}').hidden`),true,`Tab ${tab} accessible during Ollama analysis`);
    assert.equal(await evaluate(`Array.from($('editor-panel-${tab}').querySelectorAll('input,textarea,select,button')).every(control=>control.matches(':disabled'))`),true);
  }
  await send('Input.dispatchKeyEvent',{type:'keyDown',key:'Home',code:'Home'});
  assert.equal(await evaluate("$('editor-tab-description').getAttribute('aria-selected')"),'true');
  await evaluate("$('caption').focus();$('caption-verified').click();$('add-entity').click();$('add-relation').click()");
  assert.equal(await evaluate("document.activeElement.id==='caption'"),false,'Disabled fields cannot receive keyboard focus');
  await send('Input.insertText',{text:'Blocked modification'});
  assert.equal(await evaluate('JSON.stringify(annotation)'),await evaluate('cancelSnapshot.annotation'));
  await send('Emulation.setEmulatedMedia',{features:[{name:'prefers-reduced-motion',value:'reduce'}]});
  assert.equal(await evaluate("getComputedStyle(document.querySelector('.image-analysis-sweep')).animationName"),'none');
  await send('Emulation.setEmulatedMedia',{features:[]});

  await evaluate("$('cancel-ollama').click()");
  await wait("!busy && $('ollama-progress').hidden");
  assert.equal(await evaluate("$('image-analysis-overlay').hidden && !$('stage').hasAttribute('aria-busy') && !$('caption').matches(':disabled')"),true);
  assert.equal(await evaluate("Array.from(document.querySelectorAll('.editor-fields')).every(fields=>!fields.disabled)"),true);
  console.log('PASS: Chrome animated Ollama overlay, mouse/keyboard tab navigation during analysis, blocked field edits, reduced motion and unlock on cancellation.');

  assert.equal(await evaluate('JSON.stringify(annotation)'),await evaluate('cancelSnapshot.annotation'));
  assert.equal(await evaluate("$('message').textContent"),'Requête Ollama annulée.');
  await evaluate("api=cancelSnapshot.api;selectEditorTab(cancelSnapshot.tab);delete window.cancelSnapshot");
  if(process.env.ANNOTATOR_SCREENSHOT){const shot=await send('Page.captureScreenshot',{format:'png'});fs.writeFileSync(process.env.ANNOTATOR_SCREENSHOT,Buffer.from(shot.data,'base64'));}
  console.log('PASS: Chrome identity/role colors, live relation arrows/labels, layer and entity visibility, clear canvas, hidden hit testing, annotation immutability.');
  // Anatomical preset and real canvas mesh, including the overlapping head/nose hit.
  await evaluate(`
    const entity=annotation.entities[0];entity.skeleton=null;selected=0;renderEntities();
    [...$('entities').querySelectorAll('button')].find(b=>b.textContent==='+ Squelette humain').click();
    window.meshFills=0;const originalFill=ctx.fill.bind(ctx);
    ctx.fill=(...args)=>{if(Math.abs(ctx.globalAlpha-.14)<1e-8)meshFills++;originalFill(...args);};
    canvas.dispatchEvent(new PointerEvent('pointerleave'));
  `);
  await evaluate(`
    window.poseSnapshot={annotation:structuredClone(annotation),dirty,api};
    annotation.entities[0].skeleton.points.find(p=>p.name==='tête').position=[.2,.2];
    renderEntities();
    api=async(name,payload)=>{
      if(name!=='pose' || payload.points.includes('tête'))throw new Error('Placed points must not be sent for replacement');
      if(!payload.image_data.startsWith('data:image/jpeg;base64,'))throw new Error('Pose requests must send a JPEG crop');
      return {points:{'tête':{position:[.8,.8]},'coude gauche':{position:[.35,.4]}}};
    };
    [...$('entities').querySelectorAll('button')].find(b=>b.textContent==='Assister le positionnement').click();
  `);
  await wait('!busy');
  assert.deepEqual(await evaluate("annotation.entities[0].skeleton.points.find(p=>p.name==='tête').position"),[.2,.2]);
  assert.deepEqual(await evaluate("annotation.entities[0].skeleton.points.find(p=>p.name==='coude gauche').position"),[.35,.4]);
  await evaluate('annotation=poseSnapshot.annotation;dirty=poseSnapshot.dirty;api=poseSnapshot.api;renderForm();draw();delete window.poseSnapshot;placeFace(annotation.entities[0],annotation.entities[0].skeleton.points.find(p=>p.name===`tête`))');
  await assertCursor('face');
  await evaluate(`
    const bounds=canvas.getBoundingClientRect(),r=rect();
    canvas.dispatchEvent(new PointerEvent('pointerdown',{button:0,clientX:bounds.x+r.x+.23*r.w,clientY:bounds.y+r.y+.25*r.h}));
  `);
  assert.equal(await evaluate('annotation.entities[0].skeleton.points.length'),26);
  assert.equal(await evaluate("AnnotationSkeleton.faceMeshes(annotation.entities[0].skeleton)[0].triangles.length"),5);
  assert.equal(await evaluate('meshFills>=5'),true);
  assert.equal(await evaluate("$('entities').textContent.includes('6/6 repères')"),true);
  const faceBefore=await evaluate('JSON.stringify(annotation)');
  await evaluate("meshFills=0;$('overlay-faces').click()");assert.equal(await evaluate('meshFills'),0);
  assert.equal(await evaluate('JSON.stringify(annotation)'),faceBefore);
  await evaluate("$('overlay-faces').click()");
  await evaluate("document.querySelector('details').open=false;canvas.scrollIntoView({block:'center'})");
  const hit=await evaluate(`(()=>{const b=canvas.getBoundingClientRect(),r=rect(),p=annotation.entities[0].skeleton.points.find(p=>p.facial_feature==='nose').position;return {x:b.x+r.x+p[0]*r.w,y:b.y+r.y+p[1]*r.h};})()`);
  assert.equal(await evaluate(`document.elementFromPoint(${hit.x},${hit.y})?.id`),'canvas');
  const oldHead=await evaluate("JSON.stringify(annotation.entities[0].skeleton.points.find(p=>p.name==='tête').position)");
  await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:hit.x,y:hit.y});await assertCursor('grab');
  await send('Input.dispatchMouseEvent',{type:'mousePressed',x:hit.x,y:hit.y,button:'left',clickCount:1});
  await assertCursor('grabbing');
  await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:hit.x+14,y:hit.y+9,button:'left',buttons:1});
  await send('Input.dispatchMouseEvent',{type:'mouseReleased',x:hit.x+14,y:hit.y+9,button:'left',clickCount:1});
  await assertCursor('grab');
  assert.equal(await evaluate("JSON.stringify(annotation.entities[0].skeleton.points.find(p=>p.name==='tête').position)"),oldHead);
  assert.notEqual(await evaluate("JSON.stringify(annotation.entities[0].skeleton.points.find(p=>p.facial_feature==='nose').position)"),oldHead);
  await evaluate("$('save').click()");await wait('!busy && !dirty');
  await evaluate("run(()=>load(dataset.images.indexOf('photo.jpg')))");await wait('!busy && annotation.entities.length===3');
  assert.equal(await evaluate("annotation.entities[0].skeleton.points.filter(p=>p.facial_feature).length"),6);
  assert.equal(JSON.parse(fs.readFileSync(path.join(temp,'created','photo.json'))).entities[0].skeleton.points.filter(p=>p.facial_feature).length,6);
  assert.equal(await evaluate("AnnotationSkeleton.faceMeshes(annotation.entities[0].skeleton)[0].triangles.length"),5);
  console.log('PASS: Chrome anatomical preset, six-point facial mesh, visibility, nose dragging, save/reload and no synthetic segmentation.');
  await wait('img.complete && img.naturalWidth>0');
  const beforePointMode=await evaluate('JSON.stringify(annotation)');
  await evaluate(`canvas.dispatchEvent(new PointerEvent('pointerleave'));const row=[...$('entities').querySelectorAll('.joint')].find(r=>r.querySelector('input').value==='coude gauche');const pointButton=[...row.querySelectorAll('button')].find(b=>b.textContent==='Placer' || b.textContent==='Replacer');pointButton.focus();pointButton.click();`);
  await assertCursor('joint');
  assert.equal(await evaluate("document.activeElement.tagName==='BUTTON'"),true);
  await send('Input.dispatchKeyEvent',{type:'keyDown',key:'Escape',code:'Escape'});await assertCursor('default');
  assert.equal(await evaluate('JSON.stringify(annotation)'),beforePointMode);
  // Endpoint gestures are distinct from bbox/point edits and survive serialization.
  await evaluate(`
    const points=annotation.entities[0].skeleton.points;
    window.hand=points.find(p=>p.name==='main gauche');window.foot=points.find(p=>p.name==='pied gauche');
    hand.position=[.55,.45];foot.position=[.75,.58];renderEntities();draw();
  `);
  const screen=async p=>evaluate(`(()=>{const b=canvas.getBoundingClientRect(),r=rect();return {x:b.x+r.x+${p[0]}*r.w,y:b.y+r.y+${p[1]}*r.h};})()`);
  const clickPoint=async p=>{const xy=await screen(p);await send('Input.dispatchMouseEvent',{type:'mousePressed',...xy,button:'left',clickCount:1});await send('Input.dispatchMouseEvent',{type:'mouseReleased',...xy,button:'left',clickCount:1});};
  const press=async p=>{const xy=await screen(p);await send('Input.dispatchMouseEvent',{type:'mousePressed',...xy,button:'left',clickCount:1});};
  const move=async p=>{const xy=await screen(p);await send('Input.dispatchMouseEvent',{type:'mouseMoved',...xy,button:'left',buttons:1});};
  const hover=async p=>{const xy=await screen(p);await send('Input.dispatchMouseEvent',{type:'mouseMoved',...xy,buttons:0});};
  const release=async p=>{const xy=await screen(p);await send('Input.dispatchMouseEvent',{type:'mouseReleased',...xy,button:'left',clickCount:1});};
  const begin=async name=>evaluate(`(()=>{const row=[...$('entities').querySelectorAll('.joint')].find(r=>r.querySelector('input').value===${JSON.stringify(name)});[...row.querySelectorAll('button')].find(b=>b.textContent.includes('Tracer la direction') || b.textContent.includes('Redéfinir la direction')).click();canvas.scrollIntoView({block:'center'});})()`);
  await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:0,y:0,buttons:0});
  await begin('main gauche');assert.equal(await evaluate("document.activeElement===canvas"),true);
  await assertCursor('hand-origin');
  await send('Input.dispatchKeyEvent',{type:'keyDown',key:'Escape',code:'Escape'});assert.equal(await evaluate('skeletonTarget'),null);
  await assertCursor('default');
  await hover([.55,.45]);await assertCursor('grab');
  await begin('main gauche');const initialHand=await evaluate('JSON.stringify(hand)');
  await assertCursor('hand-origin');
  await clickPoint([.49,.44]);assert.equal(await evaluate('JSON.stringify(hand)'),initialHand);
  await assertCursor('hand-tip');
  await clickPoint([.61,.46]);assert.equal(await evaluate('AnnotationSkeleton.validDirection(hand.direction)'),true);
  await assertCursor('grab');
  const beforeBox=await evaluate('JSON.stringify(annotation.entities[0].bbox)');
  let direction=await evaluate('structuredClone(hand.direction)'),originalPosition=await evaluate('JSON.stringify(hand.position)');
  await hover(direction.from);await assertCursor('grab');
  await press(direction.from);assert.equal(await evaluate('gesture.type'),'direction');await assertCursor('grabbing');await move([.505,.46]);await release([.505,.46]);await assertCursor('grab');
  assert.equal(await evaluate('JSON.stringify(hand.position)'),originalPosition);
  assert.deepEqual(await evaluate('hand.direction.to'),direction.to);
  direction=await evaluate('structuredClone(hand.direction)');
  await press(direction.to);assert.equal(await evaluate('gesture.key'),'to');await move([.64,.44]);await release([.64,.44]);
  assert.deepEqual(await evaluate('hand.direction.from'),direction.from);
  const vector=await evaluate('hand.direction.to.map((v,i)=>v-hand.direction.from[i])');
  await hover([.55,.45]);await assertCursor('grab');
  await press([.55,.45]);assert.equal(await evaluate('gesture.type'),'joint');await assertCursor('grabbing');await move([.58,.47]);await release([.58,.47]);await assertCursor('grab');
  const translated=await evaluate('hand.direction.to.map((v,i)=>v-hand.direction.from[i])');
  assert.ok(vector.every((v,i)=>Math.abs(v-translated[i])<1e-12));
  const committed=await evaluate('JSON.stringify(hand.direction)');direction=await evaluate('structuredClone(hand.direction)');
  await press(direction.to);await assertCursor('grabbing');await move([.68,.5]);await evaluate("canvas.dispatchEvent(new PointerEvent('pointercancel'))");
  assert.notEqual(await evaluate('canvas.dataset.cursor'),'grabbing');await release([.68,.5]);
  await hover(direction.to);await assertCursor('grab');
  assert.equal(await evaluate('JSON.stringify(hand.direction)'),committed);
  await press(direction.to);await move([.68,.5]);await evaluate("$('overlay-skeletons').click()");await release([.68,.5]);
  assert.equal(await evaluate('JSON.stringify(hand.direction)'),committed);
  await evaluate("$('overlay-skeletons').click()");
  assert.equal(await evaluate('JSON.stringify(annotation.entities[0].bbox)'),beforeBox);
  await begin('pied gauche');await assertCursor('foot-origin');await clickPoint([.68,.6]);await assertCursor('foot-tip');await clickPoint([.82,.6]);await assertCursor('grab');
  assert.equal(await evaluate('AnnotationSkeleton.validDirection(foot.direction)'),true);
  assert.ok(Math.abs(await evaluate('AnnotationSkeleton.directionGeometry(foot,rect()).angle'))<1e-8);
  await evaluate("$('save').click()");await wait('!busy && !dirty');
  const savedDirections=await evaluate('JSON.stringify(annotation.entities[0].skeleton.points.filter(p=>p.direction))');
  await evaluate("run(()=>load(dataset.images.indexOf('photo.jpg')))");await wait('!busy');
  assert.equal(await evaluate('JSON.stringify(annotation.entities[0].skeleton.points.filter(p=>p.direction))'),savedDirections);
  console.log('PASS: Chrome hand/foot markers, two-click directions, independent endpoint edits, rigid translation, cancel/hide, bbox safety and save/reload.');
  // The support classification is explicit and independent for every limb.
  // No anatomical default is inferred from a human preset or a placed arrow.
  assert.equal(await evaluate('annotation.entities[0].skeleton.points.every(p=>!Object.hasOwn(p,"stance"))'),true);
  const stanceOptions=await evaluate(`(()=>{const row=[...$('entities').querySelectorAll('.joint')].find(r=>r.querySelector('input').value==='main gauche');const field=row.querySelector('select[aria-label="Type d’appui"]');return [...field.options].map(o=>({value:o.value,label:o.textContent}));})()`);
  assert.deepEqual(stanceOptions,[
    {value:'',label:'Non précisé'},
    {value:'digitigrade',label:'Digitigrade'},
    {value:'plantigrade',label:'Plantigrade'},
    {value:'unguligrade',label:'Onguligrade'}
  ]);
  const chooseStance=async(name,value)=>evaluate(`(()=>{const row=[...$('entities').querySelectorAll('.joint')].find(r=>r.querySelector('input').value===${JSON.stringify(name)});const field=row.querySelector('select[aria-label="Type d’appui"]');field.value=${JSON.stringify(value)};field.dispatchEvent(new Event('change',{bubbles:true}));})()`);
  const memberStance=async name=>evaluate(`annotation.entities[0].skeleton.points.find(p=>p.name===${JSON.stringify(name)}).stance`);
  const memberGeometry=()=>evaluate('JSON.stringify(annotation.entities[0].skeleton.points.map(p=>({name:p.name,parent:p.parent,position:p.position,direction:p.direction,marker:p.marker,role:p.role,facial_feature:p.facial_feature})))');
  const beforeStances=await memberGeometry();
  await chooseStance('main gauche','digitigrade');
  await chooseStance('pied gauche','plantigrade');
  assert.equal(await memberStance('main gauche'),'digitigrade');
  assert.equal(await memberStance('pied gauche'),'plantigrade');
  assert.equal(await evaluate('dirty'),true);
  assert.equal(await memberGeometry(),beforeStances,'Classifying a limb leaves its landmarks, links and arrow unchanged');
  assert.equal(await evaluate("annotation.entities[0].skeleton.points.filter(p=>p.name==='main droite' || p.name==='pied droit').every(p=>!Object.hasOwn(p,'stance'))"),true);
  // The real upgrade action and the editable name must preserve the choice.
  await evaluate("[...$('entities').querySelectorAll('button')].find(b=>b.textContent==='Compléter / corriger les articulations').click()");
  assert.equal(await memberStance('main gauche'),'digitigrade');
  assert.equal(await memberStance('pied gauche'),'plantigrade');
  const renameMember=async(previous,next)=>evaluate(`(()=>{const row=[...$('entities').querySelectorAll('.joint')].find(r=>r.querySelector('input').value===${JSON.stringify(previous)});const field=row.querySelector('input');field.value=${JSON.stringify(next)};field.dispatchEvent(new Event('input',{bubbles:true}));field.dispatchEvent(new Event('change',{bubbles:true}));})()`);
  await renameMember('main gauche','paume annotée');
  assert.equal(await memberStance('paume annotée'),'digitigrade');
  assert.equal(await evaluate(`(()=>{const row=[...$('entities').querySelectorAll('.joint')].find(r=>r.querySelector('input').value==='paume annotée');return row.querySelector('select[aria-label="Type d’appui"]').value;})()`),'digitigrade');
  await renameMember('paume annotée','main gauche');
  assert.equal(await memberGeometry(),beforeStances);
  const saveAndReloadStances=async()=>{
    await evaluate("$('save').click()");await wait('!busy && !dirty');
    await evaluate("run(()=>load(dataset.images.indexOf('photo.jpg')))");await wait('!busy && img.complete && img.naturalWidth>0');
  };
  await saveAndReloadStances();
  assert.equal(await memberStance('main gauche'),'digitigrade');
  assert.equal(await memberStance('pied gauche'),'plantigrade');
  assert.equal(await memberGeometry(),beforeStances);
  let stanceSidecar=JSON.parse(fs.readFileSync(path.join(temp,'created','photo.json')));
  assert.equal(stanceSidecar.entities[0].skeleton.points.find(p=>p.name==='main gauche').stance,'digitigrade');
  assert.equal(stanceSidecar.entities[0].skeleton.points.find(p=>p.name==='pied gauche').stance,'plantigrade');
  await chooseStance('pied gauche','unguligrade');
  await saveAndReloadStances();
  assert.equal(await memberStance('main gauche'),'digitigrade');
  assert.equal(await memberStance('pied gauche'),'unguligrade');
  assert.equal(await memberGeometry(),beforeStances);
  await chooseStance('main gauche','');
  assert.equal(await evaluate("Object.hasOwn(annotation.entities[0].skeleton.points.find(p=>p.name==='main gauche'),'stance')"),false);
  await saveAndReloadStances();
  stanceSidecar=JSON.parse(fs.readFileSync(path.join(temp,'created','photo.json')));
  assert.equal(Object.hasOwn(stanceSidecar.entities[0].skeleton.points.find(p=>p.name==='main gauche'),'stance'),false);
  assert.equal(stanceSidecar.entities[0].skeleton.points.find(p=>p.name==='pied gauche').stance,'unguligrade');
  assert.equal(await memberGeometry(),beforeStances);
  console.log('PASS: Chrome explicit per-limb digitigrade/plantigrade/unguligrade choices, no preset inference, rename/upgrade preservation, unchanged geometry and real save/reload/clear.');
  // Exercise every box/mask cursor on isolated annotations; never save this fixture.
  const savedPhoto=fs.readFileSync(path.join(temp,'created','photo.json'),'utf8');
  const cursorAnnotationBefore=await evaluate('JSON.stringify(annotation)');
  await evaluate(`
    window.cursorSnapshot={annotation:structuredClone(annotation),selected,dirty,hidden:[...hiddenEntities],layers:Object.fromEntries(overlayKinds.map(k=>[k,$('overlay-'+k).checked])),imageStyle:img.getAttribute('style'),stageStyle:$('stage').getAttribute('style')};
    cancelCanvasGesture();forceDraw=false;forceMask=null;skeletonTarget=null;hiddenEntities.clear();
    for(const kind of overlayKinds)$('overlay-'+kind).checked=true;
    annotation.entities=[{id:'cursor_box',phrase:'Boîte test curseur',role:'object',bbox:[.25,.25,.65,.65]}];annotation.attributes=[];annotation.relations=[];
    selected=0;dirty=false;renderForm();draw();canvas.scrollIntoView({block:'center'});
  `);
  await evaluate(`
    annotation.entities[0].skeleton={name:'personnalisé',points:[{name:'Appui personnalisé',role:'support',position:[.9,.4]}]};renderEntities();
    const supportRow=$('entities').querySelector('.joint');[...supportRow.querySelectorAll('button')].find(b=>b.textContent==='Tracer la direction').click();
  `);
  await assertCursor('foot-origin');
  await evaluate(`const supportRole=$('entities').querySelector('.joint select[aria-label="Nature du point"]');supportRole.value='point';supportRole.dispatchEvent(new Event('change'));`);
  assert.equal(await evaluate('skeletonTarget'),null);assert.notEqual(await evaluate('canvas.dataset.cursor'),'foot-origin');
  await evaluate('delete annotation.entities[0].skeleton;dirty=false;renderEntities();draw()');
  await evaluate(`
    window.segmentSnapshot={annotation:structuredClone(annotation),dirty,api};
    api=async(name,payload)=>{if(name!=='segment' || payload.bbox.length!==4)throw new Error('Unexpected segmentation request');return {points:[[.3,.3],[.6,.3],[.6,.6],[.3,.6]]};};
    [...$('entities').querySelectorAll('button')].find(b=>b.textContent==='Détourer depuis la boîte').click();
  `);
  await wait('!busy');
  assert.equal(await evaluate('annotation.entities[0].mask.points.length'),4);
  assert.equal(await evaluate("![...$('entities').querySelectorAll('button')].some(b=>b.textContent==='Détourer depuis la boîte')"),true,'A saved contour is not offered for automatic replacement');
  await evaluate('annotation=segmentSnapshot.annotation;dirty=segmentSnapshot.dirty;api=segmentSnapshot.api;renderForm();draw();delete window.segmentSnapshot');
  const boxFixture=await evaluate('JSON.stringify(annotation)');
  await hover([.9,.4]);await assertCursor('box');assert.equal(await evaluate("$('cursor-hint').hidden"),false);
  await hover([.45,.45]);await assertCursor('grab');
  await press([.45,.45]);await assertCursor('grabbing');await release([.45,.45]);await assertCursor('grab');
  const boxHandles=[[.25,.25],[.65,.25],[.65,.65],[.25,.65],[.45,.25],[.65,.45],[.45,.65],[.25,.45]];
  const handleCursors=['resize-nwse','resize-nesw','resize-nwse','resize-nesw','resize-ns','resize-ew','resize-ns','resize-ew'];
  for(let i=0;i<boxHandles.length;i++) {
    await hover(boxHandles[i]);await assertCursor(handleCursors[i]);
    await press(boxHandles[i]);assert.equal(await evaluate('gesture.handle'),i);await assertCursor(handleCursors[i]);
    await release(boxHandles[i]);await assertCursor(handleCursors[i]);
  }
  assert.equal(await evaluate('JSON.stringify(annotation)'),boxFixture);assert.equal(await evaluate('dirty'),false);
  await evaluate("$('draw').click()");await assertCursor('box');
  await hover([.45,.45]);await assertCursor('box');
  await press([.05,.05]);await move([.18,.18]);await assertCursor('box');
  await send('Input.dispatchKeyEvent',{type:'keyDown',key:'Escape',code:'Escape'});await release([.18,.18]);
  assert.equal(await evaluate('gesture===null && forceDraw===false'),true);
  assert.equal(await evaluate('JSON.stringify(annotation)'),boxFixture);
  const traceMask=async (button,key,polygon)=>{
    await evaluate(`$('${button}').click()`);await assertCursor(key);
    await hover(polygon[0]);await assertCursor(key);assert.equal(await evaluate("$('cursor-hint').hidden"),false);
    await press(polygon[0]);assert.equal(await evaluate('gesture.type'),'mask');await assertCursor(key);
    for(const p of polygon.slice(1))await move(p);
    await release(polygon[0]);await hover(polygon[0].map((v,i)=>(v+polygon[2][i])/2));await assertCursor('select');
  };
  await traceMask('draw-mask','mask-decor',[[.05,.7],[.22,.7],[.22,.94],[.05,.94]]);
  assert.equal(await evaluate('annotation.entities[selected].role'),'background');
  await traceMask('draw-ocr','mask-ocr',[[.72,.05],[.94,.05],[.94,.2],[.72,.2]]);
  assert.equal(await evaluate('Boolean(annotation.entities[selected].ocr)'),true);
  assert.equal(await evaluate("dataset.identities.some(item=>item.id==='asha')"),true);
  await evaluate("$('track-identity').value='asha'");
  await traceMask('draw-track-occurrence','mask-track',[[.72,.7],[.94,.7],[.94,.94],[.72,.94]]);
  assert.equal(await evaluate('annotation.entities[selected].track.id'),'asha');
  await evaluate("$('draw-mask-points').click()");await assertCursor('mask-decor');
  const polygonTrace=[[.1,.4],[.2,.4],[.2,.55],[.1,.55]];
  for(const p of polygonTrace)await clickPoint(p);
  assert.equal(await evaluate('gesture.type'),'mask-polygon');
  assert.equal(await evaluate('gesture.points.length'),4);
  await evaluate("canvas.dispatchEvent(new KeyboardEvent('keydown',{key:'Backspace',bubbles:true}))");
  assert.equal(await evaluate('gesture.points.length'),3,'Backspace removes the last contour vertex');
  await clickPoint(polygonTrace[3]);
  await evaluate("canvas.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}))");
  assert.equal(await evaluate("annotation.entities[selected].mask.points.length"),4);
  // Merely hovering every editable shape must not modify annotation or dirty state.
  const masksFixture=await evaluate('JSON.stringify(annotation)'),maskDirty=await evaluate('dirty');
  await hover([.83,.82]);await assertCursor('select');
  await press([.83,.82]);assert.equal(await evaluate('gesture'),null);await release([.83,.82]);
  await evaluate("selected=0;renderEntities();draw()");
  for(const p of [[.135,.82],[.83,.125],[.83,.82],[.45,.45],[.25,.25],[.9,.4]])await hover(p);
  assert.equal(await evaluate('JSON.stringify(annotation)'),masksFixture);assert.equal(await evaluate('dirty'),maskDirty);
  await hover([.45,.45]);await assertCursor('grab');
  await evaluate("$('overlay-boxes').click()");await assertCursor('default');
  await evaluate("$('overlay-boxes').click()");await assertCursor('grab');
  await evaluate("$('entities').firstElementChild.querySelector('.entity-swatches input').click()");await assertCursor('box');
  await evaluate("$('entities').firstElementChild.querySelector('.entity-swatches input').click()");await assertCursor('grab');
  await evaluate("$('overlay-all').click()");await assertCursor('default');assert.equal(await evaluate("$('cursor-hint').hidden"),true);
  await press([.45,.45]);await release([.45,.45]);
  assert.equal(await evaluate('JSON.stringify(annotation)'),masksFixture);
  await evaluate("$('overlay-all').click();$('draw-mask').click()");await assertCursor('mask-decor');
  await evaluate("$('overlay-masks').click()");assert.notEqual(await evaluate('canvas.dataset.cursor'),'mask-decor');
  assert.equal(await evaluate('forceMask'),null);await evaluate("$('overlay-masks').click()");
  // Force object-fit margins even on a square source, then send a real mouse move.
  await evaluate("img.style.height='180px';img.style.maxHeight='none';draw();canvas.scrollIntoView({block:'center'})");
  await evaluate('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))');
  await evaluate("$('draw').click()");
  const margin=await evaluate('(()=>{const b=canvas.getBoundingClientRect(),r=rect();return {x:b.x+r.x/2,y:b.y+r.y+r.h/2,padding:r.x};})()');
  assert.ok(margin.padding>8,'The image has a real object-fit margin');
  await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:margin.x,y:margin.y});await assertCursor('default');
  assert.equal(await evaluate("$('cursor-hint').hidden"),true);
  await hover([.9,.4]);await assertCursor('box');assert.equal(await evaluate("$('cursor-hint').hidden"),false);
  await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:1,y:1});
  assert.equal(await evaluate("$('cursor-hint').hidden"),true,'The adjacent tool hint disappears on canvas exit');
  assert.equal(await evaluate('JSON.stringify(annotation)'),masksFixture);
  await evaluate(`
    cancelCanvasGesture();forceDraw=false;forceMask=null;skeletonTarget=null;
    annotation=cursorSnapshot.annotation;selected=cursorSnapshot.selected;dirty=cursorSnapshot.dirty;hiddenEntities.clear();cursorSnapshot.hidden.forEach(id=>hiddenEntities.add(id));
    for(const [kind,value] of Object.entries(cursorSnapshot.layers))$('overlay-'+kind).checked=value;
    if(cursorSnapshot.imageStyle===null)img.removeAttribute('style');else img.setAttribute('style',cursorSnapshot.imageStyle);
    if(cursorSnapshot.stageStyle===null)$('stage').removeAttribute('style');else $('stage').setAttribute('style',cursorSnapshot.stageStyle);
    renderForm();status(dirty?'Modifiée · non sauvegardée':'Annotation sauvegardée');draw();delete window.cursorSnapshot;
  `);
  assert.equal(await evaluate('JSON.stringify(annotation)'),cursorAnnotationBefore);assert.equal(await evaluate('dirty'),false);
  assert.equal(fs.readFileSync(path.join(temp,'created','photo.json'),'utf8'),savedPhoto,'Temporary cursor annotations were never saved');
  console.log('PASS: Chrome SVG decoding, box/point/face and hand/foot cursors, eight resize handles, decor/person/OCR masks, hover immutability, layer/entity visibility, letterboxing, cancellation, hint exit and snapshot restoration.');
  await evaluate("run(()=>load(dataset.images.indexOf('document.txt')))");await wait("!busy && !$('text-preview').hidden");
  assert.equal(await evaluate("$('text-preview').textContent"),'Bonjour 😀 dataset.');
  await evaluate("const selection=window.getSelection(),range=document.createRange();range.setStart($('text-preview').firstChild,0);range.setEnd($('text-preview').firstChild,7);selection.removeAllRanges();selection.addRange(range);$('annotate-selection').click();$('save').click()");
  await wait("!busy && !dirty && revision !== null");
  assert.equal(JSON.parse(fs.readFileSync(path.join(temp,'created','document.json'))).entities[0].text_span.text,'Bonjour');
  await evaluate("run(()=>load(dataset.images.indexOf('voice.wav')))");await wait("!busy && !$('audio-preview').hidden");
  await evaluate("$('add-segment').click();const field=$('segments').querySelector('textarea');field.value='Parole';field.dispatchEvent(new Event('input'));$('save').click()");await wait("!busy && !dirty && revision !== null");
  assert.equal(JSON.parse(fs.readFileSync(path.join(temp,'created','voice.json'))).segments[0].text,'Parole');
  if(fs.existsSync(path.join(source,'clip.webm'))){await evaluate("run(()=>load(dataset.images.indexOf('clip.webm')))");await wait("!busy && !$('video-preview').hidden");assert.equal(await evaluate("$('stage').hidden"),true);}
  await evaluate("$('caption').value='';$('caption').dispatchEvent(new Event('input'));$('save').click()");await wait('!busy && !dirty');
  const savedPath=await evaluate('dataset.images[index].replace(/\\.[^/.]+$/,\".json\")');assert.equal(JSON.parse(fs.readFileSync(path.join(temp,'created',savedPath))).captions.primary,'');
  await evaluate("$('repair').click()");await wait('!busy');assert.deepEqual(errors,[]);
  console.log('PASS: Chrome create/import, text preview and selection, audio segments/save, video player, repair button, no JavaScript errors.');
  // Conversion is available outside the creation details and reports completed
  // server work one file at a time. Keep this last: earlier fixtures use JPG.
  const created=path.join(temp,'created'),jpeg=fs.readFileSync(path.join(created,'photo.jpg'));
  fs.copyFileSync(path.join(created,'photo.jpg'),path.join(created,'conversion-2.jpg'));
  fs.copyFileSync(path.join(created,'photo.jpg'),path.join(created,'conversion-3.jpeg'));
  const preservedPng=fs.readFileSync(path.join(source,'photo.png'));
  fs.writeFileSync(path.join(created,'already.png'),preservedPng);
  fs.mkdirSync(path.join(created,'masks'),{recursive:true});
  fs.writeFileSync(path.join(created,'masks/excluded.jpg'),jpeg);
  await evaluate("$('open').requestSubmit()");await wait('!busy');
  await evaluate("run(()=>load(dataset.images.indexOf('photo.jpg')))");await wait('!busy && img.complete && img.naturalWidth>0');
  const beforePngAnnotation=JSON.parse(fs.readFileSync(path.join(created,'photo.json'),'utf8'));
  assert.equal(await evaluate("!$('create-dataset').open && $('convert-png').getClientRects().length>0 && !$('convert-png').disabled"),true);
  assert.equal(await evaluate("$('png-conversion').closest('#open,#workspace')===null"),true,'Progress remains visible outside the inert editor/navigation');
  await evaluate(`
    window.pngProgressEvents=[];
    window.pngProgressObserver=new MutationObserver(()=>{
      const bar=$('png-conversion-progress');
      pngProgressEvents.push({value:bar.value,max:bar.max,status:$('png-conversion-status').textContent});
    });
    pngProgressObserver.observe($('png-conversion-progress'),{attributes:true,attributeFilter:['value','max']});
    window.pngOriginalFetch=window.fetch;
    window.pngStepHeld=false;
    window.fetch=async(...args)=>{
      const response=await pngOriginalFetch(...args);
      let body={};try{body=JSON.parse(args[1]?.body || '{}');}catch{}
      if(String(args[0]).includes('api/convert.php') && (body.action || body.phase)==='step' && !pngStepHeld){
        pngStepHeld=true;
        await new Promise(resolve=>{window.releasePngStep=resolve;});
      }
      return response;
    };
    $('convert-png').click();
  `);
  await wait('pngStepHeld && typeof releasePngStep === "function"');
  assert.equal(await evaluate("busy && !$('png-conversion').hidden && $('png-conversion-progress').getClientRects().length>0"),true);
  assert.equal(await evaluate("$('png-conversion-progress').max"),3);
  assert.equal(await evaluate("$('png-conversion-cancel').disabled"),false);
  await evaluate('releasePngStep()');
  await wait("!busy && dataset.images.includes('photo.png') && $('png-conversion-progress').value===3");
  await evaluate('window.fetch=pngOriginalFetch');
  const progressEvents=await evaluate('pngProgressEvents');
  for(const value of [1,2,3])assert.ok(progressEvents.some(event=>event.max===3 && event.value===value),`Real PNG progress includes ${value}/3: ${JSON.stringify(progressEvents)}`);
  const conversionText=await evaluate("$('png-conversion').textContent");
  assert.match(conversionText,/3\s*\/\s*3/);assert.match(conversionText,/100\s*%/);
  assert.equal(await evaluate('dataset.images[index]'),'photo.png','Conversion preserves the image being annotated, including when it is already saved');
  assert.equal(await evaluate("$('filename').textContent"),'photo.png');
  assert.equal(await evaluate("annotation.image"),'photo.png');
  for(const name of ['photo.png','conversion-2.png','conversion-3.png'])assert.ok(fs.readFileSync(path.join(created,name)).subarray(0,8).equals(Buffer.from([137,80,78,71,13,10,26,10])));
  for(const name of ['photo.jpg','conversion-2.jpg','conversion-3.jpeg'])assert.equal(fs.existsSync(path.join(created,name)),false);
  assert.ok(fs.readFileSync(path.join(created,'already.png')).equals(preservedPng));
  assert.ok(fs.readFileSync(path.join(created,'masks/excluded.jpg')).equals(jpeg));
  const backups=fs.readdirSync(created).filter(name=>name.startsWith('photo.jpg.converted-') && name.endsWith('.bak'));
  assert.equal(backups.length,1);assert.ok(fs.readFileSync(path.join(created,backups[0])).equals(jpeg));
  const convertedAnnotation=JSON.parse(fs.readFileSync(path.join(created,'photo.json'),'utf8'));
  assert.equal(convertedAnnotation.image,'photo.png');delete convertedAnnotation.image;
  const expectedAnnotation=structuredClone(beforePngAnnotation);delete expectedAnnotation.image;
  assert.deepEqual(convertedAnnotation,expectedAnnotation,'PNG conversion preserves dimensions, stance, skeleton, regions and annotation metadata');
  const pngIndex=JSON.parse(fs.readFileSync(path.join(created,'dataset.index.json'),'utf8'));
  const pngEntry=Object.values(pngIndex.profiles.annotations.splits).flat().find(entry=>entry.path==='photo.png');
  assert.ok(pngEntry);assert.equal(pngEntry.bytes,fs.statSync(path.join(created,'photo.png')).size);
  assert.equal(pngEntry.sha256,crypto.createHash('sha256').update(fs.readFileSync(path.join(created,'photo.png'))).digest('hex'));
  assert.equal(pngEntry.annotation.sha256,crypto.createHash('sha256').update(fs.readFileSync(path.join(created,'photo.json'))).digest('hex'));
  // An unreadable JPEG is reported while the next valid image still converts.
  fs.writeFileSync(path.join(created,'broken.jpg'),'not a decodable image');
  fs.writeFileSync(path.join(created,'fresh.jpg'),jpeg);
  await evaluate("$('convert-png').click()");await wait("!busy && dataset.images.includes('fresh.png') && $('png-conversion-progress').value===2");
  assert.equal(await evaluate("$('png-conversion-progress').max"),2);
  const failedText=await evaluate("$('png-conversion').textContent");
  assert.match(failedText,/(?:1\s*(?:échec|erreur)|(?:échec|erreur)\D*1)/i);
  assert.match(failedText,/broken\.jpg/);
  assert.equal(fs.readFileSync(path.join(created,'broken.jpg'),'utf8'),'not a decodable image');
  assert.equal(await evaluate('dataset.images[index]'),'photo.png');
  // Lose the final response only after the real server has committed it. The
  // next click must recover its mapping from status before planning a new job.
  fs.writeFileSync(path.join(created,'lost-selection.jpg'),jpeg);
  await evaluate("$('open').requestSubmit()");await wait('!busy');
  await evaluate("run(()=>load(dataset.images.indexOf('lost-selection.jpg')))");await wait('!busy && img.complete && img.naturalWidth>0');
  await evaluate(`
    window.pngLostFinalResponse=false;
    window.fetch=async(...args)=>{
      const response=await pngOriginalFetch(...args);
      let body={};try{body=JSON.parse(args[1]?.body || '{}');}catch{}
      if(String(args[0]).includes('api/convert.php') && body.action==='step'){
        const state=await response.clone().json();
        if(state.done && state.result?.source==='lost-selection.jpg' && state.result.status==='converted'){
          pngLostFinalResponse=true;
          throw new Error('Simulated lost final PNG response');
        }
      }
      return response;
    };
    $('convert-png').click();
  `);
  await wait('!busy && pngLostFinalResponse');
  await evaluate('window.fetch=pngOriginalFetch');
  assert.equal(fs.existsSync(path.join(created,'lost-selection.jpg')),false);
  assert.ok(fs.existsSync(path.join(created,'lost-selection.png')),'The final server step completed despite its lost response');
  assert.match(await evaluate("$('png-conversion-status').textContent"),/Simulated lost final PNG response/);
  await evaluate("$('convert-png').click()");await wait("!busy && dataset.images[index]==='lost-selection.png'");
  assert.equal(await evaluate("$('filename').textContent"),'lost-selection.png');
  assert.equal(await evaluate('annotation.image'),'lost-selection.png');
  assert.equal(await evaluate('img.complete && img.naturalWidth>0'),true);
  // Cancel through a real mouse click while the first completed step response
  // is held. No second image may start; resuming retains the same job cursor.
  fs.unlinkSync(path.join(created,'broken.jpg'));
  for(const name of ['cancel-1.jpg','cancel-2.jpg','cancel-3.jpg'])fs.writeFileSync(path.join(created,name),jpeg);
  await evaluate("$('open').requestSubmit()");await wait('!busy');
  await evaluate("run(()=>load(dataset.images.indexOf('cancel-1.jpg')))");await wait('!busy && img.complete && img.naturalWidth>0');
  await evaluate(`
    window.pngStepHeld=false;delete window.releasePngStep;
    window.fetch=async(...args)=>{
      const response=await pngOriginalFetch(...args);
      let body={};try{body=JSON.parse(args[1]?.body || '{}');}catch{}
      if(String(args[0]).includes('api/convert.php') && body.action==='step' && !pngStepHeld){
        pngStepHeld=true;
        await new Promise(resolve=>{window.releasePngStep=resolve;});
      }
      return response;
    };
    $('convert-png').click();
  `);
  await wait('pngStepHeld && typeof releasePngStep === "function"');
  assert.equal(await evaluate("busy && !$('png-conversion-cancel').hidden && !$('png-conversion-cancel').disabled && !$('png-conversion-cancel').closest('[inert]')"),true);
  const cancelPosition=await evaluate("(()=>{const button=$('png-conversion-cancel');button.scrollIntoView({block:'center'});const bounds=button.getBoundingClientRect();return {x:bounds.x+bounds.width/2,y:bounds.y+bounds.height/2};})()");
  assert.equal(await evaluate(`document.elementFromPoint(${cancelPosition.x},${cancelPosition.y})?.id`),'png-conversion-cancel');
  await send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...cancelPosition});
  await send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,...cancelPosition});
  assert.equal(await evaluate("$('png-conversion-cancel').disabled"),true);
  await evaluate('window.fetch=pngOriginalFetch;releasePngStep()');await wait('!busy');
  assert.equal(await evaluate("$('png-conversion-progress').value"),1);
  assert.equal(await evaluate("$('png-conversion-progress').max"),3);
  assert.match(await evaluate("$('png-conversion-title').textContent"),/arrêtée/i);
  assert.equal(await evaluate('dataset.images[index]'),'cancel-1.png');
  assert.equal(fs.existsSync(path.join(created,'cancel-1.jpg')),false);
  assert.ok(fs.existsSync(path.join(created,'cancel-1.png')));
  for(const stem of ['cancel-2','cancel-3']){
    assert.ok(fs.readFileSync(path.join(created,stem+'.jpg')).equals(jpeg));
    assert.equal(fs.existsSync(path.join(created,stem+'.png')),false);
  }
  await evaluate("$('convert-png').click()");await wait("!busy && $('png-conversion-progress').value===3 && dataset.images.includes('cancel-3.png')");
  assert.equal(await evaluate("$('png-conversion-progress').max"),3,'Resume retains the original total and completed cursor');
  assert.equal(await evaluate('dataset.images[index]'),'cancel-1.png');
  assert.equal(await evaluate('annotation.image'),'cancel-1.png');
  for(const stem of ['cancel-1','cancel-2','cancel-3']){
    assert.equal(fs.existsSync(path.join(created,stem+'.jpg')),false);
    assert.ok(fs.readFileSync(path.join(created,stem+'.png')).subarray(0,8).equals(Buffer.from([137,80,78,71,13,10,26,10])));
  }
  await evaluate('pngProgressObserver.disconnect()');
  assert.deepEqual(errors,[]);
  console.log('PASS: Chrome visible PNG conversion action, live per-file progress, preserved selection/annotations/dimensions/stance, unchanged PNG/masks, source backups, indexed hashes, per-file errors, lost-final-response recovery and real cancellation/resume.');
 } finally {ws?.close();chrome?.kill();php?.kill();ollama?.close();await sleep(300);fs.rmSync(temp,{recursive:true,force:true,maxRetries:4,retryDelay:100});}
})().catch(e=>{console.error(e);process.exitCode=1;});
