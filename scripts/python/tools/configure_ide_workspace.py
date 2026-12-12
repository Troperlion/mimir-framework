#!/usr/bin/env python3
"""Configure project-local IDE integrations without replacing personal settings."""
import argparse
import copy
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

EDITORS={'vscode','jetbrains','neovim','emacs','sublime'}
ALIASES={'vscodium':'vscode','code':'vscode','jetbrain':'jetbrains','idea':'jetbrains','clion':'jetbrains','webstorm':'jetbrains','nvim':'neovim'}

def editors(value):
    values={ALIASES.get(v.strip().lower(),v.strip().lower()) for v in value.split(',')}
    if values=={'all'}:return sorted(EDITORS)
    if values=={'none'}:return []
    if not values or values-EDITORS:raise ValueError('IDE inconnus : '+value+' (all, none, vscode, jetbrains, neovim, emacs, sublime)')
    return sorted(values)

def clean_jsonc(source):
    # Keep offsets and newlines intact for surgical edits, including JSONC comments.
    pattern=r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/'
    text=re.sub(pattern,lambda m: ''.join('\n' if c=='\n' else ' ' for c in m[0]) if m[0].startswith(('//','/*')) else m[0],source)
    return re.sub(r',(?=\s*[}\]])',' ',text)

class Node:
    def __init__(self,source):
        self.source=source;self.clean=clean_jsonc(source);self.decoder=json.JSONDecoder()
        self.tree,end=self.parse(0)
        if self.clean[end:].strip():raise ValueError('Contenu apres le JSON')
    def parse(self,index):
        text=self.clean
        while index<len(text) and text[index].isspace():index+=1
        start=index;children={};items=[]
        if text[index]=='{':
            value={};index+=1
            while True:
                while text[index].isspace():index+=1
                if text[index]=='}':index+=1;break
                key,index=self.decoder.raw_decode(text,index)
                if not isinstance(key,str):raise ValueError('Cle JSON invalide')
                if key in value:raise ValueError('Cle JSON dupliquee : '+key)
                while text[index].isspace():index+=1
                if text[index]!=':':raise ValueError('Deux-points attendu')
                node,index=self.parse(index+1);value[key]=node['value'];children[key]=node
                while text[index].isspace():index+=1
                if text[index]==',':index+=1
                elif text[index]!='}':raise ValueError('Virgule attendue')
        elif text[index]=='[':
            value=[];index+=1
            while True:
                while text[index].isspace():index+=1
                if text[index]==']':index+=1;break
                node,index=self.parse(index);value.append(node['value']);items.append(node)
                while text[index].isspace():index+=1
                if text[index]==',':index+=1
                elif text[index]!=']':raise ValueError('Virgule attendue')
        else:value,index=self.decoder.raw_decode(text,index)
        return {'start':start,'end':index,'value':value,'children':children,'items':items},index

def patch_jsonc(source,wanted,previous):
    ast=Node(source);edits=[]
    if not isinstance(ast.tree['value'],dict):raise ValueError('La configuration doit être un objet JSON')
    def encoded(value,node):
        prefix=re.match(r'[ \t]*',source[source.rfind('\n',0,node['start'])+1:])[0]
        return json.dumps(value,ensure_ascii=False,indent=2).replace('\n','\n'+prefix)
    def insert(node,values,object_keys=False):
        if not values:return
        members=list(node['children'].values()) if object_keys else node['items']
        if members:
            last=members[-1]['end'];tail=source[last:node['end']-1];plain=clean_jsonc(tail)
            if ',' not in plain:edits.append((last,last,','))
        line=source[source.rfind('\n',0,node['end']-1)+1:node['end']-1]
        closing=line if not line.strip() else re.match(r'[ \t]*',source[source.rfind('\n',0,node['start'])+1:])[0]
        indent=closing+'  '
        chunks=[]
        for entry in values:
            if object_keys:key,value=entry;piece=json.dumps(key,ensure_ascii=False)+': '+json.dumps(value,ensure_ascii=False,indent=2)
            else:piece=json.dumps(entry,ensure_ascii=False,indent=2)
            chunks.append(indent+piece.replace('\n','\n'+indent))
        edits.append((node['end']-1,node['end']-1,'\n'+',\n'.join(chunks)+'\n'+closing))
    def walk(node,desired,old):
        current=node['value']
        if isinstance(current,dict) and isinstance(desired,dict):
            missing=[]
            for key,value in desired.items():
                if key not in current:missing.append((key,value))
                else:walk(node['children'][key],value,old.get(key) if isinstance(old,dict) else None)
            insert(node,missing,True)
        elif isinstance(current,list) and isinstance(desired,list):
            additions=[]
            for value in desired:
                identity='label' if isinstance(value,dict) and 'label' in value else 'name' if isinstance(value,dict) and 'name' in value else None
                found=next((i for i,v in enumerate(current) if isinstance(v,dict) and identity and v.get(identity)==value[identity]),None)
                if identity and found is not None:
                    prior=next((v for v in old or [] if isinstance(v,dict) and v.get(identity)==value[identity]),None)
                    span=node['items'][found];raw=source[span['start']:span['end']]
                    if current[found]==prior and current[found]!=value and clean_jsonc(raw)==raw:edits.append((span['start'],span['end'],encoded(value,span)))
                elif value not in current:additions.append(value)
            insert(node,additions)
        elif current!=desired and old is not None and current==old:edits.append((node['start'],node['end'],encoded(desired,node)))
    walk(ast.tree,wanted,previous)
    for start,end,value in sorted(edits,key=lambda e:(e[0],e[1],e[2]!=','),reverse=True):source=source[:start]+value+source[end:]
    Node(source)  # Verify the edited document before scheduling any writes.
    return source

def atomic(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink():raise ValueError('Configuration IDE symbolique non modifiable : '+str(path))
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as stream:stream.write(text)
        if path.exists():os.chmod(tmp,path.stat().st_mode & 0o777)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def configure(root,build,targets):
    root=root.resolve();build=build.resolve();state_file=root/'.mimir/ide/workspace.json'
    if state_file.is_symlink():raise ValueError('Etat IDE symbolique : '+str(state_file))
    previous=json.loads(state_file.read_text()) if state_file.exists() else {}
    prior=previous.get('managed',{});managed={};pending={};notes=[]
    def relative(path):return os.path.relpath(path,root).replace(os.sep,'/')
    def json_file(name,desired):
        path=root/name;managed[name]=desired
        if path.is_symlink():raise ValueError('Configuration IDE symbolique : '+str(path))
        if path.exists():
            raw=path.read_text(encoding='utf-8');patched=patch_jsonc(raw,desired,prior.get(name,{}))
        else:raw=None;patched=json.dumps(desired,ensure_ascii=False,indent=2)+'\n'
        if raw!=patched:pending[path]=patched
    def owned(name,text):
        path=root/name
        if path.is_symlink():raise ValueError('Configuration IDE symbolique : '+str(path))
        if path.exists() and path.read_text()!=prior.get(name) and path.read_text()!=text:
            notes.append('Fichier personnel conservé : '+name);return
        managed[name]=text
        if not path.exists() or path.read_text()!=text:pending[path]=text
    def xml_file(name,tree):
        ET.indent(tree,space='  ');owned(name,ET.tostring(tree,encoding='unicode')+'\n')
    def component(name):
        return ET.Element('component',{'name':name})
    required=['ide/lua/mimir-api.lua','ide/javascript/mimir.d.ts','ide/rust/Cargo.toml',
              'ide/csharp/Mimir.csproj','ide/csharp/MimirApi.g.cs','ide/rest/openapi.json','ide/rest/mimir.http']
    for file in required:
        if not (root/file).is_file():raise ValueError('Helper IDE manquant : '+file)
    lua={'runtime.version':'Lua 5.3','workspace.library':['ide/lua'],'workspace.checkThirdParty':False}
    preset=root/'ide/vscode/settings.json'
    settings=json.loads(preset.read_text()) if preset.exists() else {'Lua.runtime.version':'Lua 5.3','Lua.workspace.library':['${workspaceFolder}/ide/lua']}
    settings.update({'rust-analyzer.linkedProjects':['ide/rust/Cargo.toml'],'C_Cpp.default.compileCommands':str(build/'compile_commands.json'),'C_Cpp.default.configurationProvider':'ms-vscode.cmake-tools'})
    settings.setdefault('prettier.prettierPath','./node_modules/prettier')
    for language in ('c','cpp'):
        formatting=settings.setdefault('['+language+']',{})
        formatting.setdefault('editor.defaultFormatter','esbenp.prettier-vscode')
        formatting.setdefault('editor.formatOnSave',True)
    # LuaLS shares .luarc across clients; retain all local format/lint preferences.
    json_file('.luarc.json',lua)
    js_path=root/'jsconfig.json'
    if not js_path.exists():json_file('jsconfig.json',{'extends':'./ide/javascript/jsconfig.json'})
    else:
        js=Node(js_path.read_text()).tree['value']
        if js.get('extends')!='./ide/javascript/jsconfig.json':
            if isinstance(js.get('include'),list):json_file('jsconfig.json',{'include':['ide/javascript/mimir.d.ts']})
            elif 'extends' not in js:
                json_file('jsconfig.json',{'include':(['**/*'] if 'files' not in js else [])+['ide/javascript/mimir.d.ts']})
            else:notes.append('jsconfig.json hérité conservé : inclure ide/javascript/mimir.d.ts dans sa configuration de base si nécessaire.')
    owned('.clangd','CompileFlags:\n  CompilationDatabase: '+json.dumps(relative(build),ensure_ascii=False)+'\n')
    python=sys.executable
    tool_args=['${workspaceFolder}/scripts/python/tools/ide_tool.py']
    tasks=[]
    for action,label in [('build','compiler'),('check-api','vérifier les stubs'),('generate-api','régénérer les stubs'),('package-vscode','empaqueter les outils VS Code'),('install-vscode','installer les outils VS Code locaux'),('annotor','démarrer Annotor')]:
        tasks.append({'label':'Mímir : '+label,'type':'process','command':python,'args':tool_args+[action],'options':{'cwd':'${workspaceFolder}'},'problemMatcher':['$gcc'] if action=='build' else []})
    if 'vscode' in targets:
        json_file('.vscode/settings.json',settings)
        extension_preset=root/'ide/vscode/extensions.json'
        extensions=json.loads(extension_preset.read_text()) if extension_preset.exists() else {}
        recommendations=extensions.setdefault('recommendations',[])
        for extension in ['sumneko.lua','rust-lang.rust-analyzer','ms-vscode.cmake-tools','ms-vscode.cpptools','mimir.mimir-mpk','mimir-local.annotor-viewer','esbenp.prettier-vscode']:
            if extension not in recommendations:recommendations.append(extension)
        json_file('.vscode/extensions.json',extensions)
        json_file('.vscode/tasks.json',{'version':'2.0.0','tasks':tasks})
        json_file('Mimir.code-workspace',{'folders':[{'path':'.'}]})
    if 'jetbrains' in targets:
        for title,folder,typ in [('Mimir Lua','ide/lua','EmmyLua'),('Mimir JavaScript','ide/javascript','javaScript')]:
            tree=component('libraryTable');lib=ET.SubElement(tree,'library',{'name':title,'type':typ});classes=ET.SubElement(lib,'CLASSES');ET.SubElement(classes,'root',{'url':'file://$PROJECT_DIR$/'+folder});ET.SubElement(lib,'JAVADOC');ET.SubElement(lib,'SOURCES')
            xml_file('.idea/libraries/'+title.replace(' ','_')+'.xml',tree)
        # JavaScript project library mapping. Preserve unrelated mappings verbatim
        # by creating a dedicated project-generated file only on first setup.
        tree=ET.Element('project',{'version':'4'});mapping=ET.SubElement(tree,'component',{'name':'JavaScriptLibraryMappings'});ET.SubElement(mapping,'file',{'url':'PROJECT','libraries':'{Mimir JavaScript}'})
        xml_file('.idea/jsLibraryMappings.xml',tree)
        for module in (root/'.idea').glob('*.iml'):
            if module.is_symlink():continue
            original=module.read_text();tree=ET.fromstring(original,parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)));manager=tree.find("./component[@name='NewModuleRootManager']")
            if manager is None:continue
            for lib in ['Mimir Lua','Mimir JavaScript']:
                if not any(e.get('name')==lib for e in manager.findall('orderEntry')):ET.SubElement(manager,'orderEntry',{'type':'library','name':lib,'level':'project'})
            # Update only when dependencies were missing; never reformat every run.
            if not all(name in original for name in ['name="Mimir Lua"','name="Mimir JavaScript"']):
                ET.indent(tree,space='  ');pending[module]=ET.tostring(tree,encoding='unicode')+'\n'
        if not list((root/'.idea').glob('*.iml')):notes.append('JetBrains : bibliothèques créées ; EmmyLua doit être installé. Dans un projet sans module, rattacher Mimir Lua dans Structure du projet. CLion utilise directement CMake.')
        for action,label in [('build','Build'),('check-api','Check_API'),('generate-api','Generate_API'),('annotor','Annotor')]:
            tree=component('ProjectRunConfigurationManager');cfg=ET.SubElement(tree,'configuration',{'default':'false','name':'Mimir '+label,'type':'ShConfigurationType'})
            for key,value in {'SCRIPT_TEXT':'','INDEPENDENT_SCRIPT_PATH':'true','SCRIPT_PATH':'$PROJECT_DIR$/scripts/python/tools/ide_tool.py','SCRIPT_OPTIONS':action,'INDEPENDENT_SCRIPT_WORKING_DIRECTORY':'true','SCRIPT_WORKING_DIRECTORY':'$PROJECT_DIR$','INTERPRETER_PATH':python,'INTERPRETER_OPTIONS':'','EXECUTE_IN_TERMINAL':'true'}.items():ET.SubElement(cfg,'option',{'name':key,'value':value})
            ET.SubElement(cfg,'method',{'v':'2'});xml_file('.idea/runConfigurations/Mimir_'+label+'.xml',tree)
    if 'sublime' in targets:
        json_file('Mimir.sublime-project',{'folders':[{'path':'.'}],'settings':{'LSP':{'lua-language-server':{'enabled':True},'LSP-typescript':{'enabled':True},'rust-analyzer':{'enabled':True,'settings':{'rust-analyzer.linkedProjects':[str(root/'ide/rust/Cargo.toml')]}}}},'build_systems':[{'name':'Mímir : compiler','cmd':[python,str(root/'scripts/python/tools/ide_tool.py'),'build'],'working_dir':str(root)}]})
    if 'neovim' in targets:owned('.mimir/ide/neovim.lua','-- Load explicitly with :luafile .mimir/ide/neovim.lua\ndofile('+json.dumps(str(root/'ide/neovim/mimir.lua'),ensure_ascii=False)+')\n')
    if 'emacs' in targets:owned('.mimir/ide/emacs.el',';;; Load explicitly; no automatic execution from dir-locals.\n(load-file '+json.dumps(str(root/'ide/emacs/mimir.el'),ensure_ascii=False)+')\n')
    manifest={'version':1,'build_dir':str(build),'compile_commands':str(build/'compile_commands.json'),'editors':targets,'managed':{**prior,**managed},'helpers':required,'tools':{'lua-language-server':shutil.which('lua-language-server'),'rust-analyzer':shutil.which('rust-analyzer'),'typescript-language-server':shutil.which('typescript-language-server'),'code':shutil.which('code'),'codium':shutil.which('codium')},'notes':notes}
    pending[state_file]=json.dumps(manifest,ensure_ascii=False,indent=2)+'\n'
    # All JSON/XML parses and planning complete before any file is modified.
    for file,text in pending.items():
        if not file.exists() or file.read_text()!=text:atomic(file,text);print('[IDE] '+relative(file))
    for note in notes:print('[IDE] '+note)
    print('[IDE] Éditeurs : '+', '.join(targets)+' ; stubs Lua/JS/Rust/C#/REST disponibles ; aucune installation globale.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3]);parser.add_argument('--build-dir',type=Path);parser.add_argument('--editors',default='all');parser.add_argument('--validate',action='store_true')
    parser.add_argument('--print-editors',action='store_true',help='Afficher les identifiants normalisés sans écrire de fichiers')
    args=parser.parse_args()
    try:
        targets=editors(args.editors)
        if args.print_editors:
            print(','.join(targets) or 'none')
            return
        if args.validate or not targets:return
        configure(args.root,args.build_dir or args.root/'build',targets)
    except (ValueError,KeyError,IndexError,OSError,ET.ParseError) as e:parser.exit(1,'[error] Configuration IDE : '+str(e)+'\n')
if __name__=='__main__':main()
