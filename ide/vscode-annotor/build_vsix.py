#!/usr/bin/env python3
"""Package the local extension offline, including the shared Annotor render helpers."""
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import zipfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
pkg=json.loads((HERE/'package.json').read_text())
for name in ('overlays.js','skeleton-model.js'):
    shutil.copyfile(ROOT/'annotator/assets'/name,HERE/'media/vendor'/name)
shutil.copyfile(ROOT/'LICENSE',HERE/'LICENSE')
shutil.copyfile(ROOT/'COPYRIGHT',HERE/'COPYRIGHT')
manifest=ET.Element('PackageManifest',{'Version':'2.0.0','xmlns':'http://schemas.microsoft.com/developer/vsx-schema/2011'})
meta=ET.SubElement(manifest,'Metadata')
ET.SubElement(meta,'Identity',{'Language':'fr-FR','Id':pkg['name'],'Version':pkg['version'],'Publisher':pkg['publisher']})
ET.SubElement(meta,'DisplayName').text=pkg['displayName']
ET.SubElement(meta,'Description',{'{http://www.w3.org/XML/1998/namespace}space':'preserve'}).text=pkg['description']
ET.SubElement(meta,'Categories').text='Other'
props=ET.SubElement(meta,'Properties')
for key,value in {'Engine':pkg['engines']['vscode'],'ExtensionDependencies':'','ExtensionPack':'','LocalizedLanguages':'','ExecutesCode':'true','ExtensionKind':'workspace'}.items():
    ET.SubElement(props,'Property',{'Id':'Microsoft.VisualStudio.Code.'+key,'Value':value})
install=ET.SubElement(manifest,'Installation');ET.SubElement(install,'InstallationTarget',{'Id':'Microsoft.VisualStudio.Code'})
ET.SubElement(manifest,'Dependencies');assets=ET.SubElement(manifest,'Assets')
for typ,file in [('Microsoft.VisualStudio.Code.Manifest','package.json'),('Microsoft.VisualStudio.Services.Content.Details','README.md'),('Microsoft.VisualStudio.Services.Content.License','LICENSE')]:
    ET.SubElement(assets,'Asset',{'Type':typ,'Path':'extension/'+file,'Addressable':'true'})
content=ET.Element('Types',{'xmlns':'http://schemas.openxmlformats.org/package/2006/content-types'})
for ext,mime in {'json':'application/json','js':'text/javascript','css':'text/css','md':'text/markdown','vsixmanifest':'text/xml'}.items():ET.SubElement(content,'Default',{'Extension':ext,'ContentType':mime})
ET.SubElement(content,'Override',{'PartName':'/extension/LICENSE','ContentType':'text/plain'})
ET.SubElement(content,'Override',{'PartName':'/extension/COPYRIGHT','ContentType':'text/plain'})
files=[HERE/name for name in ('package.json','extension.js','model.js','html.js','dataset.js','dataset-provider.js','README.md','LICENSE','COPYRIGHT')]+sorted((HERE/'media').rglob('*'))
output=HERE/'dist'/f"{pkg['name']}-{pkg['version']}.vsix";output.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('extension.vsixmanifest',ET.tostring(manifest,encoding='utf-8',xml_declaration=True))
    z.writestr('[Content_Types].xml',ET.tostring(content,encoding='utf-8',xml_declaration=True))
    for file in files:
        if file.is_file():z.write(file,'extension/'+str(file.relative_to(HERE)))
print(output)
