#!/usr/bin/env python3
"""Guard the native CPU staging fast path when Layer gains a new member."""
from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
source=(root/'src/Layers.hpp').read_text().split('struct Layer {',1)[1].split('    Layer()',1)[0]
source=re.sub(r'//[^\n]*|/\*.*?\*/','',source,flags=re.S)
statements=[];current='';depth=0
for ch in source:
    if ch=='{':
        if depth==0:current=''
        depth+=1
    elif ch=='}':
        depth-=1
        if depth==0:current=''
    elif depth==0:
        current+=ch
        if ch==';':statements.append(current.strip());current=''
fields=set()
for statement in statements:
    match=re.match(r'(?:std::(?:string|vector<.*>)|size_t|bool|float|int|tensor\*|LayerType|Mimir::DType|ActivationType|BranchType|MergeOperation)\s+(\w+)\b',statement)
    if not match:raise AssertionError(f'Unrecognised Layer data member: {statement}')
    fields.add(match[1])
metadata=(root/'src/Serialization/LayerMetadata.hpp').read_text()
stage=(root/'src/runtimes/BackwardStagePool.hpp').read_text()
covered=set(re.findall(r'target\.(\w+)\s*=',stage))|{'weights','bias'}
for table in re.findall(r'copyFields\(source,Metadata::(\w+)\(\)\)',stage):
    table_body=metadata.split(f'inline const auto& {table}()',1)[1].split('return fields;',1)[0]
    covered.update(re.findall(r'&Layer::(\w+)',table_body))
missing=fields-covered
assert not missing, f'Backward staging drops Layer metadata: {sorted(missing)}'
assert fields, 'Layer parser found no members'
print(f'BACKWARD_STAGING_METADATA_OK {len(fields)} Layer members covered')
