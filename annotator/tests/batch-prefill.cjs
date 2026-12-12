// Exercise the actual serial queue with mocked HTTP calls, without a dataset/model.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const source=fs.readFileSync(require('node:path').join(__dirname,'../assets/app.js'),'utf8').split('let batchStopped=false;')[1];
async function scenario({limit=2,existing=[],fail=[],stop=false,dirty=false,abort=false}={}) {
  const nodes=new Map();
  const $=id=>{if(!nodes.has(id))nodes.set(id,{value:0,disabled:false,children:[],replaceChildren(...v){this.children=v;},append(v){this.children.push(v);}});return nodes.get(id);};
  $('batch-limit').value=limit;
  const calls=[],writes=[];let active=0,maximum=0;
  const dataset={root:'/temporary',images:['a.png','b.png','c.png','text.txt'],annotated:[],media:{'a.png':{kind:'image'},'b.png':{kind:'image'},'c.png':{kind:'image'},'text.txt':{kind:'text'}},state:{}};
  const context={$,dataset,index:0,dirty,document:{createElement:()=>({})},Number,Set,
    run:async fn=>fn(),renderDatasetBrowser(){},progress(){},message(){},load:async()=>{},
    api:async(name,data)=>{
      calls.push([name,data.image]);
      if(name==='load')return {exists:existing.includes(data.image),annotation:{},revision:null};
      if(name==='save'){writes.push(data.image);assert.equal(data.revision,null);return {};}
    },
    ollamaApi:async(name,data)=>{
      active++;maximum=Math.max(maximum,active);await new Promise(r=>setTimeout(r,2));active--;
      if(stop)$('batch-stop').onclick();
      if(abort){const error=new Error('cancel');error.name='AbortError';throw error;}
      return {annotation:{prefill_source:'ollama_vision',detection_failed:fail.includes(data.image)}};
    }};
  vm.runInNewContext('let batchStopped=false;'+source,context);
  await $('batch-start').onclick();
  assert.ok(maximum<=1,'Only one Ollama request at a time');
  assert.equal($('batch-stop').hidden,true);
  return {writes,calls,nodes};
}
(async()=>{
  assert.deepEqual((await scenario()).writes,['a.png','b.png']);
  assert.deepEqual((await scenario({limit:3,existing:['a.png'],fail:['b.png']})).writes,['c.png']);
  assert.deepEqual((await scenario({limit:3,stop:true})).writes,['a.png']);
  assert.deepEqual((await scenario({limit:3,abort:true})).writes,[]);
  assert.deepEqual((await scenario({dirty:true})).writes,['b.png']);
  await assert.rejects(scenario({limit:1.5}),/entier positif/);
  console.log('PASS: serial batch, run limit, existing JSON, errors, stop, cancellation, dirty editor, invalid limit.');
})().catch(error=>{console.error(error);process.exitCode=1;});
