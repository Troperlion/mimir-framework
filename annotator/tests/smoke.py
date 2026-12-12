#!/usr/bin/env python3
"""Isolated HTTP integration test; no access to the user's dataset."""
import base64
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.cookiejar
import json
import os
from pathlib import Path
import re
import shlex
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import urllib.parse
import zlib

APP = Path(__file__).resolve().parents[1]
PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC')

def rgb_png(width, height):
    def chunk(kind, data):
        body = kind + data
        return struct.pack('!I',len(data)) + body + struct.pack('!I',zlib.crc32(body) & 0xffffffff)
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend((20,20,20) if 20 <= x < 44 and 20 <= y < 44 else (235,235,235))
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR',struct.pack('!2I5B',width,height,8,2,0,0,0)) + chunk(b'IDAT',zlib.compress(rows)) + chunk(b'IEND',b'')


class OllamaMock(BaseHTTPRequestHandler):
    requests = []
    caption = ('Une scène de test éclairée par une lumière douce. ' + 'Les détails visibles et leur position sont décrits avec précision. ' * 24).strip()

    def do_GET(self):
        if self.path != '/api/tags': self.send_error(404); return
        response = json.dumps({'models':[{'name':'qwen3-vl:2b'}, {'name':'test-model:latest'}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(response)))
        self.end_headers();self.wfile.write(response)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.requests.append(body)
        requested_context = body.get('options', {}).get('num_ctx', 4096)
        context_error = None
        if 'CONTEXT_RETRY_TEST' in body['prompt'] and requested_context < 32768:
            context_error = 'request (20000 tokens) exceeds the available context size (16384 tokens), try increasing it'
        if 'CONTEXT_LOCKED_TEST' in body['prompt']:
            context_error = 'request (7061 tokens) exceeds the available context size (4096 tokens), try increasing it'
        if 'CONTEXT_HUGE_TEST' in body['prompt']:
            context_error = 'request (100000 tokens) exceeds the available context size (16384 tokens), try increasing it'
        if context_error:
            response = json.dumps({'error':context_error}).encode()
            self.send_response(400)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(response)))
            self.end_headers();self.wfile.write(response);return
        if 'budget test' in body['prompt']:
            response = json.dumps({
                'response':'',
                'thinking':'<think>Still reasoning',
                'done':True,
                'done_reason':'length',
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(response)))
            self.end_headers()
            self.wfile.write(response)
            return
        if 'points squelettiques' in body['prompt']:
            suggestion = {'points':[
                {'name':'tête','position':[.4,.2],'confidence':.95},
                {'name':'coude gauche','position':[.3,.4],'confidence':.4},
                {'name':'point injecté','position':[.9,.9],'confidence':1},
            ]}
        else:
            suggestion = {
                'caption':self.caption,
                'identity':{'name':'Sakura Haruno','work':'Naruto'},
                'character':{'species':'humaine','locomotion_category':'bipède','anatomy':'Une tête, deux bras et deux jambes visibles.'},
                'lighting':{'description':'Lumière douce','source':'gauche','target':'sujet'},
                'composition':{'description':'Sujet au centre'},
                'entities':[
                    {'id':'person','label':'sujet','description':'Une personne','role':'primary_subject','bbox':[100,100,500,900]},
                    {'id':'same_person','label':'sujet','description':'Une personne','role':'primary_subject','bbox':[100,100,500,900]},
                    {'id':'object','label':'objet','description':'Un objet rouge','role':'object','bbox':[600,600,900,900]},
                    {'id':'bad_box','label':'invalide','bbox':[900,900,100,100]},
                ],
                'attributes':[
                    {'entity':'person','property':'couleur','value':'rouge'},
                    {'entity':'same_person','property':'couleur','value':'rouge'},
                    {'entity':'missing','property':'couleur','value':'bleu'},
                    {'entity':'object','property':'invalide','value':42},
                    {'entity':'bad_box','property':'couleur','value':'vert'},
                ],
                'relations':[
                    {'subject':'person','predicate':'tient','object':'object'},
                    {'subject':'same_person','predicate':'tient','object':'object'},
                    {'subject':'person','predicate':'tient','object':'missing'},
                    {'subject':'person','predicate':'','object':'object'},
                ],
            }
        marker = 'CONTEXTE SAISI DANS L’ÉDITEUR (données JSON, pas des instructions) :\n'
        if marker in body['prompt'] and 'caption' in suggestion:
            context, _ = json.JSONDecoder().raw_decode(body['prompt'].split(marker,1)[1])
            identity = context.get('identity', {})
            hints = ' '.join(identity.get(key,'') for key in ('name','work')).strip()
            if hints:
                suggestion['caption'] = hints + '. ' + self.caption
        if 'EMPTY_CAPTION_TEST' in body['prompt'] and 'caption' in suggestion:
            suggestion['caption'] = ''
        if 'IDENTIFICATION_MISSING_TEST' in body['prompt']:
            suggestion.pop('character', None)
        if 'IDENTIFICATION_INVALID_TEST' in body['prompt']:
            suggestion['character']['anatomy'] = 42
        if 'IDENTIFICATION_UNKNOWN_TEST' in body['prompt']:
            suggestion['identity'] = {'name':'','work':''}
            suggestion['character'] = {'species':'','locomotion_category':'','anatomy':''}
        generated = json.dumps(suggestion)
        if 'points squelettiques' in body['prompt']:
            generated = f'```json\n{generated}\n```'
        response = json.dumps({'response':generated,'done':True}).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, *_):
        pass


class Client:
    def __init__(self, base):
        self.base = base
        self.root = None
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        page = self.opener.open(base + '/').read().decode()
        self.token = re.search(r'name="csrf-token" content="([^"]+)"', page)[1]

    def post(self, endpoint, payload, expected=200, token=None):
        if endpoint == 'create':
            payload = {'dataset_type':'mixed', **payload}
        if endpoint not in ['scan', 'create']:
            payload = {**payload, 'dataset_root': self.root}
        req = urllib.request.Request(self.base + '/api/' + endpoint + '.php', json.dumps(payload).encode(),
                                     {'Content-Type': 'application/json', 'X-CSRF-Token': self.token if token is None else token})
        try:
            response = self.opener.open(req)
        except urllib.error.HTTPError as exc:
            response = exc
        raw = response.read()
        try:
            result = json.loads(raw)
        except ValueError:
            raise AssertionError((endpoint, response.code, raw))
        assert response.code == expected, (endpoint, response.code, result)
        if endpoint == 'scan' and response.code == 200:
            self.root = result['root']
        return result

    def upload(self, root, relative_path, content, expected=200, token=None):
        boundary = 'lumen-test-boundary'
        fields = [('dataset_root', str(root)), ('relative_path', relative_path)]
        chunks = []
        for name, value in fields:
            chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
        filename = relative_path.rsplit('/', 1)[-1]
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode())
        chunks.append(content + f'\r\n--{boundary}--\r\n'.encode())
        req = urllib.request.Request(self.base + '/api/upload.php', b''.join(chunks), {
            'Content-Type': f'multipart/form-data; boundary={boundary}',
            'X-CSRF-Token': self.token if token is None else token})
        try:
            response = self.opener.open(req)
        except urllib.error.HTTPError as exc:
            response = exc
        result = json.loads(response.read())
        assert response.code == expected, ('upload', response.code, result)
        return result


def main():
    with tempfile.TemporaryDirectory(prefix='lumen-annotation-test-') as temp:
        root = Path(temp) / 'dataset'
        (root / 'portraits').mkdir(parents=True)
        (root / 'animals').mkdir()
        for name in ['portraits/étoile.PNG', 'portraits/second.png', 'animals/dog.png']:
            (root / name).write_bytes(PNG)
        originals = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.png')}
        (Path(temp) / 'outside.png').write_bytes(PNG)
        (root / 'escape.png').symlink_to(Path(temp) / 'outside.png')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        base = f'http://127.0.0.1:{port}'
        ollama = ThreadingHTTPServer(('127.0.0.1',0),OllamaMock)
        ollama_thread = threading.Thread(target=ollama.serve_forever,daemon=True);ollama_thread.start()
        sessions = Path(temp) / 'sessions'; sessions.mkdir()
        cmd = [os.environ.get('PHP_BIN', 'php'), *shlex.split(os.environ.get('PHP_ARGS', '')), '-d', 'session.save_path=' + str(sessions), '-S', f'127.0.0.1:{port}', '-t', str(APP)]
        with tempfile.TemporaryFile() as log:
            environment = os.environ.copy()
            environment['ANNOTATOR_OLLAMA_URL'] = f'http://127.0.0.1:{ollama.server_port}'
            environment.pop('ANNOTATOR_VISION_MODEL', None)
            process = subprocess.Popen(cmd, stdout=log, stderr=log, env=environment)
            try:
                for _ in range(100):
                    try:
                        client = Client(base)
                        break
                    except urllib.error.URLError:
                        if process.poll() is not None:
                            log.seek(0)
                            raise RuntimeError(log.read().decode())
                        time.sleep(.05)
                else:
                    raise RuntimeError('PHP server unavailable')
                assert client.post('agents', {})['settings']['context'] == 16384
                directories = client.post('directories', {'path':temp})
                assert directories['path'] == str(Path(temp).resolve())
                assert client.post('directories', {'path':temp}, expected=403, token='invalid')
                # Creation choices persist and are enforced on the server.
                client.post('create', {'parent':temp,'name':'missing-type','dataset_type':None}, 400)
                client.post('create', {'parent':temp,'name':'bad-type','dataset_type':'unknown'}, 400)
                client.post('create', {'parent':temp,'name':'bad-format','image_format':'gif'}, 400)
                client.post('create', {'parent':temp,'name':'text-convert','dataset_type':'text','image_format':'png'}, 400)
                typed = client.post('create', {'parent':temp,'name':'text-only','dataset_type':'text'})
                client.upload(typed['root'], 'image.png', PNG, 400)
                client.upload(typed['root'], '.annotation_config.json', b'{}', 409)
                client.upload(typed['root'], 'text.txt', b'Texte')
                client.post('scan', {'root':typed['root']})
                loaded = client.post('load', {'image':'text.txt'})
                loaded['annotation']['captions']['primary']=''
                client.post('save', {'image':'text.txt','annotation':loaded['annotation'],'revision':None})
                assert 'text.txt' in client.post('scan', {'root':typed['root']})['annotated']
                assert client.post('load', {'image':'text.txt'})['annotation']['captions']['primary']==''
                if Path('/usr/bin/convert').exists():
                    for fmt, suffix, signature in [('png','png',b'\x89PNG'),('jpeg','jpg',b'\xff\xd8'),('webp','png',b'\x89PNG'),('bmp','png',b'\x89PNG')]:
                        created_format = client.post('create', {'parent':temp,'name':'format-'+fmt,'dataset_type':'image','image_format':fmt})
                        dest = Path(created_format['root'])
                        assert json.loads((dest/'.annotation_config.json').read_text())['image_format']==fmt
                        result = client.upload(dest, 'nested/photo.png', PNG)
                        assert result['relative_path']=='nested/photo.'+suffix
                        assert (dest/result['relative_path']).read_bytes().startswith(signature)
                        assert client.upload(dest, 'nested/photo.png', PNG)['skipped']
                        client.upload(dest, 'masks/photo_mask.png', PNG)
                        assert (dest/'masks/photo_mask.png').read_bytes()==PNG
                        client.upload(dest, 'wrong.txt', b'text', 400)
                        legacy_annotation = {'image':'photo.png','captions':{'primary':''}}
                        migrated = client.upload(dest, 'nested/photo.png.json', json.dumps(legacy_annotation).encode())
                        assert migrated['relative_path']=='nested/photo.'+suffix+'.json'
                        client.post('scan', {'root':str(dest)})
                        loaded = client.post('load', {'image':'nested/photo.'+suffix})
                        loaded['annotation']['captions']['primary']=''
                        saved = client.post('save', {'image':'nested/photo.'+suffix,'annotation':loaded['annotation'],'revision':loaded['revision']})
                        assert 'nested/photo.'+suffix in client.post('scan', {'root':str(dest)})['annotated']
                        loaded['annotation']['captions']['primary']=None
                        client.post('save', {'image':'nested/photo.'+suffix,'annotation':loaded['annotation'],'revision':saved['revision']}, 400)
                    # Default automatic conversion, including formats PHP cannot inspect itself.
                    auto = Path(client.post('create', {'parent':temp,'name':'automatic-png','dataset_type':'image'})['root'])
                    pixels = Path(temp)/'conversion-source.png'; pixels.write_bytes(PNG)
                    encoded = {}
                    for fmt in ['webp','bmp','gif','tiff','ppm']:
                        encoded[fmt] = subprocess.check_output(['/usr/bin/convert',str(pixels),fmt+':-'])
                        result = client.upload(auto, 'import-'+fmt+'.'+fmt, encoded[fmt])
                        assert result['relative_path']=='import-'+fmt+'.png'
                        assert (auto/result['relative_path']).read_bytes().startswith(b'\x89PNG')
                        assert client.upload(auto, 'import-'+fmt+'.'+fmt, encoded[fmt])['skipped']
                        side = client.upload(auto, 'import-'+fmt+'.'+fmt+'.json', b'{"captions":{"primary":""}}')
                        assert side['relative_path']=='import-'+fmt+'.png.json'
                    jpeg = subprocess.check_output(['/usr/bin/convert',str(pixels),'jpeg:-'])
                    client.upload(auto, 'preserve.JPG', jpeg)
                    client.upload(auto, 'preserve-png.PNG', PNG)
                    assert (auto/'preserve.JPG').read_bytes()==jpeg
                    assert (auto/'preserve-png.PNG').read_bytes()==PNG
                    scanned = client.post('scan', {'root':str(auto)})
                    assert len(scanned['images'])==7
                    for fmt in encoded:
                        assert client.post('load', {'image':'import-'+fmt+'.png'})['annotation']['image']=='import-'+fmt+'.png'
                    # Existing datasets: preserve original bytes, canonical/legacy annotations,
                    # partition assignments, and resume paths; rescanning is idempotent.
                    existing = Path(temp)/'automatic-existing'; existing.mkdir()
                    for fmt, content in encoded.items(): (existing/('scan-'+fmt+'.'+fmt)).write_bytes(content)
                    (existing/'scan-webp.webp.json').write_text('{"image":"scan-webp.webp","captions":{"primary":"Existing"}}')
                    index = {'schema':'mimir.dataset_index','version':1,'producer':'mimir.annotator',
                             'profiles':{'annotations':{'format':'annotated_images_v1','splits':{'train':[],
                             'validation':[{'path':'scan-webp.webp'}],'test':[]}}}}
                    (existing/'dataset.index.json').write_text(json.dumps(index))
                    (existing/'.annotation_state.json').write_text(json.dumps({'last_image':'scan-webp.webp','annotated':[]}))
                    result = client.post('scan', {'root':str(existing),'refresh_index':False})
                    assert sorted(result['images'])==sorted('scan-'+fmt+'.png' for fmt in encoded)
                    assert result['state']['last_image']=='scan-webp.png'
                    native = json.loads((existing/'dataset.index.json').read_text())
                    assert native['profiles']['annotations']['splits']['validation'][0]['path']=='scan-webp.png'
                    for fmt, content in encoded.items():
                        backups=list(existing.glob('scan-'+fmt+'.'+fmt+'.converted-*.bak'))
                        assert len(backups)==1 and backups[0].read_bytes()==content
                        assert (existing/('scan-'+fmt+'.png')).read_bytes().startswith(b'\x89PNG')
                    assert client.post('load', {'image':'scan-webp.png'})['annotation']['captions']['primary']=='Existing'
                    assert not client.post('scan', {'root':str(existing)})['repairs']
                    print('PASS: automatic PNG imports/scans, TIFF/GIF/BMP/WebP/PPM, retries, original backups, annotations, index partitions and resume paths.')
                    print('PASS: required dataset type, persisted import policy, PNG/JPEG encoding and legacy policy normalization, conversion retries, unchanged masks and optional descriptions.')
                # Multimodal import, repair, temporal annotation, and byte ranges.
                import io
                import wave
                mixed = Path(temp)/'mixed'; mixed.mkdir()
                (mixed/'sample.png').write_bytes(PNG)
                (mixed/'sample.jpg').write_bytes(PNG)
                client.post('scan', {'root':str(mixed)})
                assert (mixed/'sample_png.png').exists() and (mixed/'sample.jpg').exists()
                text = 'Été 😀 : une personne parle.'
                client.upload(mixed, 'document.txt', text.encode())
                audio = io.BytesIO()
                with wave.open(audio, 'wb') as wav:
                    wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(8000); wav.writeframes(b'\0\0'*16000)
                client.upload(mixed, 'voice.wav', audio.getvalue())
                video = mixed/'clip.webm'
                if Path('/usr/bin/ffmpeg').exists():
                    subprocess.run(['/usr/bin/ffmpeg','-v','error','-f','lavfi','-i','color=c=black:s=32x24:d=2','-c:v','libvpx','-y',str(video)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                scan = client.post('scan', {'root':str(mixed)})
                assert scan['media']['document.txt']['kind'] == 'text'
                assert scan['media']['voice.wav']['kind'] == 'audio'
                loaded = client.post('load', {'image':'document.txt'})
                assert loaded['annotation']['captions']['primary'] == text
                annotation = loaded['annotation']
                annotation['entities'] = [{'id':'passage','phrase':'Été','role':'object','text_span':{'start':0,'end':3,'text':'Été'}}]
                saved = client.post('save', {'image':'document.txt','annotation':annotation,'revision':None})
                annotation['entities'][0]['text_span']['text'] = 'Non'
                client.post('save', {'image':'document.txt','annotation':annotation,'revision':saved['revision']}, 400)
                loaded = client.post('load', {'image':'voice.wav'})
                annotation = loaded['annotation']; annotation['segments'] = [{'start':0.1,'end':1.5,'text':'Parole.'}]
                if Path('/usr/bin/ffprobe').exists(): assert abs(loaded['media']['duration']-2) < .01
                saved = client.post('save', {'image':'voice.wav','annotation':annotation,'revision':None})
                assert client.post('load', {'image':'voice.wav'})['annotation']['segments'] == annotation['segments']
                annotation['segments'][0]['end'] = -1
                client.post('save', {'image':'voice.wav','annotation':annotation,'revision':saved['revision']}, 400)
                query = urllib.parse.urlencode({'dataset_root':str(mixed),'image':'voice.wav'})
                response = client.opener.open(urllib.request.Request(base+'/api/image.php?'+query, headers={'Range':'bytes=0-31'}))
                assert response.status == 206 and response.read() == audio.getvalue()[:32]
                if video.exists():
                    loaded = client.post('load', {'image':'clip.webm'})
                    assert loaded['media']['kind'] == 'video'
                    annotation = loaded['annotation']; annotation['segments'] = [{'start':0,'end':1,'text':'Écran noir.'}]
                    client.post('save', {'image':'clip.webm','annotation':annotation,'revision':None})
                loaded = client.post('load', {'image':'sample.jpg'})
                annotation = loaded['annotation']; annotation['image']='wrong.png'; annotation['width']=99; annotation['height']=88; del annotation['quality']; del annotation['captions']['alternatives']
                annotation['entities']=[{'id':'box','phrase':'zone','role':'object','bbox':[.8,.9,.1,.2]}]
                sidecar = mixed/'sample.jpg.json'
                sidecar.write_text(json.dumps(annotation))
                scan = client.post('scan', {'root':str(mixed)})
                fixed = json.loads((mixed/'sample.json').read_text())
                assert fixed['image']=='sample.jpg' and fixed['width']==1 and fixed['height']==1
                assert fixed['entities'][0]['bbox']==[.1,.2,.8,.9]
                assert list(mixed.glob('sample.json.repair-*.bak')) and scan['repairs']
                assert not client.post('scan', {'root':str(mixed)})['repairs']
                defaults = client.post('agents', {})['settings']
                assert defaults['context'] == 16384
                configured = {**defaults, 'context':32768, 'temperature':0.25, 'timeout':120, 'system_prompt':'Décris les faits visibles.\nRespecte les noms fournis.'}
                assert client.post('agents', {'settings':configured})['settings'] == configured
                assert client.post('agents', {})['settings'] == configured
                client.post('agents', {'settings':{'url':'http://example.com'}},expected=400)
                client.post('agents', {'settings':{'context':-1}},expected=400)
                client.post('agents', {'settings':{'system_prompt':[]}},expected=400)
                client.post('agents', {'settings':{'system_prompt':'x'*65537}},expected=400)
                client.post('agents', {'settings':{'pose_enabled':False}})
                client.post('pose', {'image':'sample.jpg','bbox':[.1,.1,.9,.9],'points':['tête']},expected=503)
                before_requests = len(OllamaMock.requests)
                client.post('agents', {'settings':{'vision_enabled':False,'ocr_enabled':False}})
                disabled = client.post('detect', {'image':'sample.jpg'})['annotation']
                assert disabled.get('detection_vision_skipped') and len(OllamaMock.requests)==before_requests
                client.post('agents', {'settings':configured})
                client.post('detect', {'image':'sample.jpg'})
                assert OllamaMock.requests[-1]['options']['num_ctx']==32768
                assert OllamaMock.requests[-1]['options']['temperature']==0.25
                assert OllamaMock.requests[-1]['system']==configured['system_prompt']
                client.post('agents', {'settings':defaults})
                before_detection = (mixed/'sample.json').read_bytes()
                detected = client.post('detect', {
                    'image':'sample.jpg',
                    'image_data':'data:image/png;base64,' + base64.b64encode(PNG).decode(),
                })
                assert 'annotation' in detected
                assert detected['annotation']['captions']['primary'] == OllamaMock.caption
                assert detected['annotation']['identity'] == {'name':'Sakura Haruno','work':'Naruto'}
                expected_character = {'species':'humaine','locomotion_category':'bipède','anatomy':'Une tête, deux bras et deux jambes visibles.'}
                assert detected['annotation']['character'] == expected_character
                assert detected['annotation']['lighting']['description'] == 'Lumière douce'
                assert any(entity['phrase']=='Une personne' for entity in detected['annotation']['entities'])
                entities_by_phrase = {e['phrase']:e['id'] for e in detected['annotation']['entities']}
                person_id, object_id = entities_by_phrase['Une personne'], entities_by_phrase['Un objet rouge']
                assert detected['annotation']['attributes'] == [{'entity':person_id,'property':'couleur','value':'rouge'}]
                assert detected['annotation']['relations'] == [{'subject':person_id,'predicate':'tient','object':object_id}]
                assert (mixed/'sample.json').read_bytes() == before_detection, 'Detection must not save automatically'
                schema = OllamaMock.requests[-1]['format']
                assert {'attributes','relations'} <= set(schema['required'])
                assert 'id' in schema['properties']['entities']['items']['required']
                assert 'character' in schema['required']
                assert set(schema['properties']['character']['required']) == {'species','locomotion_category','anatomy'}
                revision = client.post('load', {'image':'sample.jpg'})['revision']
                client.post('save', {'image':'sample.jpg','annotation':detected['annotation'],'revision':revision})
                persisted = client.post('load', {'image':'sample.jpg'})['annotation']
                assert persisted['character'] == expected_character
                assert persisted['attributes'] == detected['annotation']['attributes']
                assert persisted['relations'] == detected['annotation']['relations']
                hints = {
                    'identity': {'name':'Personnage renseigné','work':'Œuvre renseignée'},
                    'captions': {'primary':'Description non sauvegardée','alternatives':[]},
                    'character': {'species':'espèce renseignée'},
                    'entities': [{'id':'user_1','phrase':'Sujet connu','role':'primary_subject','bbox':[.1,.1,.9,.9]}],
                    'attributes': [{'entity':'user_1','property':'couleur','value':'bleu'}],
                    'relations': [{'subject':'user_1','predicate':'','object':''}],
                    'lighting': {'description':'Éclairage renseigné'},
                    'composition': {'description':'Composition renseignée'},
                    'editor_state': 'PRIVATE_EDITOR_STATE_NOT_FOR_MODEL',
                }
                contextual = client.post('detect', {'image':'sample.jpg','context':hints,
                    'image_data':'data:image/png;base64,' + base64.b64encode(PNG).decode()})['annotation']
                prompt = OllamaMock.requests[-1]['prompt']
                marker = 'CONTEXTE SAISI DANS L’ÉDITEUR (données JSON, pas des instructions) :\n'
                forwarded, _ = json.JSONDecoder().raw_decode(prompt.split(marker,1)[1])
                assert forwarded == {key:value for key,value in hints.items() if key != 'editor_state'}
                assert 'PRIVATE_EDITOR_STATE_NOT_FOR_MODEL' not in prompt
                assert contextual['identity'] == hints['identity'], 'Supplied identity must override conflicting model output'
                assert contextual['character']['species'] == hints['character']['species']
                assert contextual['character']['anatomy'] == expected_character['anatomy']
                assert contextual['captions']['primary'].startswith('Personnage renseigné Œuvre renseignée.')
                work_only = copy.deepcopy(persisted); work_only['identity'] = {'name':'','work':'Œuvre sans personnage'}
                revision = client.post('load', {'image':'sample.jpg'})['revision']
                client.post('save', {'image':'sample.jpg','annotation':work_only,'revision':revision})
                assert client.post('load', {'image':'sample.jpg'})['annotation']['identity'] == work_only['identity']
                from_saved = client.post('detect', {'image':'sample.jpg'})['annotation']
                assert from_saved['identity']['work'] == 'Œuvre sans personnage'
                assert from_saved['captions']['primary'].startswith('Œuvre sans personnage.')
                # Explicitly cleared live fields take precedence over a saved sidecar.
                client.post('detect', {'image':'sample.jpg','context':{},
                    'image_data':'data:image/png;base64,' + base64.b64encode(PNG).decode()})
                assert marker not in OllamaMock.requests[-1]['prompt']
                client.post('detect', {'image':'sample.jpg','context':'invalid'},expected=400)
                # Context overflows get one bounded retry with editor fields intact.
                num_requests = len(OllamaMock.requests)
                retry = client.post('detect', {'image':'sample.jpg','context':{'identity':{'name':'CONTEXT_RETRY_TEST'}},
                    'image_data':'data:image/png;base64,' + base64.b64encode(PNG).decode()})['annotation']
                assert not retry.get('detection_failed')
                assert len(OllamaMock.requests) == num_requests + 2
                first, second = OllamaMock.requests[-2:]
                assert first['options']['num_ctx'] == 16384 and second['options']['num_ctx'] == 32768
                assert first['prompt'] == second['prompt'] and first['images'] == second['images']
                saved_bytes = (mixed/'sample.json').read_bytes()
                for marker in ('CONTEXT_LOCKED_TEST','CONTEXT_HUGE_TEST','EMPTY_CAPTION_TEST','IDENTIFICATION_MISSING_TEST','IDENTIFICATION_INVALID_TEST'):
                    num_requests = len(OllamaMock.requests)
                    failed = client.post('detect', {'image':'sample.jpg','context':{'identity':{'name':marker}},
                        'image_data':'data:image/png;base64,' + base64.b64encode(PNG).decode()})['annotation']
                    assert failed.get('detection_failed') is True, failed
                    assert failed.get('detection_warning'), failed
                    assert len(OllamaMock.requests) == num_requests + 1, 'No unbounded retry'
                    assert (mixed/'sample.json').read_bytes() == saved_bytes
                unknown = client.post('detect', {'image':'sample.jpg','context':{'captions':{'primary':'IDENTIFICATION_UNKNOWN_TEST'}},
                    'image_data':'data:image/png;base64,' + base64.b64encode(PNG).decode()})['annotation']
                assert not unknown.get('detection_failed')
                assert not unknown.get('identity', {}).get('name')
                assert unknown['character'] == {'species':'','locomotion_category':'','anatomy':''}
                # Restore a successful request for the shared request-shape checks below.
                client.post('detect', {'image':'sample.jpg','context':{},
                    'image_data':'data:image/png;base64,' + base64.b64encode(PNG).decode()})


                assert OllamaMock.requests and OllamaMock.requests[-1]['images']
                assert OllamaMock.requests[-1]['model']=='qwen3-vl:2b'
                assert OllamaMock.requests[-1]['options']['num_predict'] == -1
                assert OllamaMock.requests[-1]['options']['num_ctx'] == 16384
                assert OllamaMock.requests[-1]['system'] == defaults['system_prompt'], 'Default prefill instructions are sent as the editable system prompt'
                assert base64.b64decode(OllamaMock.requests[-1]['images'][0]) == PNG
                # Every ratio is bounded at the final Ollama request boundary.
                for width, height in [(769,1),(1024,1024),(2040,2880),(2880,2040),(2048,2048),(4096,256),(256,4096)]:
                    image_bytes = rgb_png(width,height)
                    client.post('detect', {'image':'sample.jpg',
                        'image_data':'data:image/png;base64,' + base64.b64encode(image_bytes).decode()})
                    sent = base64.b64decode(OllamaMock.requests[-1]['images'][0])
                    size = json.loads(subprocess.check_output([os.environ.get('PHP_BIN','php'), '-r',
                        '$s=getimagesizefromstring(stream_get_contents(STDIN));echo json_encode([$s[0],$s[1]]);'],input=sent))
                    scale = min(1,1024/max(width,height))
                    assert size == [max(1,int(width*scale+0.5)),max(1,int(height*scale+0.5))], (width,height,size)
                    if scale == 1: assert sent == image_bytes
                # Also cover callers that omit the browser's reduced preview.
                (mixed/'large.png').write_bytes(rgb_png(2040,2880))
                original_hash = hashlib.sha256((mixed/'large.png').read_bytes()).hexdigest()
                client.post('detect', {'image':'large.png'})
                sent = base64.b64decode(OllamaMock.requests[-1]['images'][0])
                size = json.loads(subprocess.check_output([os.environ.get('PHP_BIN','php'), '-r',
                    '$s=getimagesizefromstring(stream_get_contents(STDIN));echo json_encode([$s[0],$s[1]]);'],input=sent))
                assert size == [725,1024]
                assert hashlib.sha256((mixed/'large.png').read_bytes()).hexdigest() == original_hash
                (mixed/'large.png').unlink()
                print('PASS: Ollama receives images bounded to 1024 pixels for every ratio, with and without browser previews; originals preserved.')
                pose = client.post('pose',{
                    'image':'sample.jpg',
                    'image_data':'data:image/png;base64,' + base64.b64encode(PNG).decode(),
                    'bbox':[.1,.1,.9,.9],
                    'points':['tête','coude gauche']
                })
                assert pose['points']=={'tête':{'position':[.4,.2],'confidence':.95}}
                assert OllamaMock.requests[-1]['options']['num_predict'] == -1
                assert OllamaMock.requests[-1]['format']['properties']['points']['items']['properties']['name']['enum'] == ['tête','coude gauche']
                assert base64.b64decode(OllamaMock.requests[-1]['images'][0]) == PNG
                budget = client.post('pose',{'image':'sample.jpg','bbox':[.1,.1,.9,.9],'points':['budget test']},expected=503)
                assert 'épuisé son budget de génération' in budget['error']
                ollama.shutdown()
                ollama.server_close()
                unavailable = client.post('pose',{'image':'sample.jpg','bbox':[.1,.1,.9,.9],'points':['tête']}, expected=503)
                assert 'Modèle de vision local indisponible' in unavailable['error']
                assert 'Connection refused' in unavailable['error']
                python = os.environ.get('ANNOTATOR_PYTHON') or str(APP.parent / '.venv/bin/python')
                if Path(python).is_file() and subprocess.run([python,'-c','import cv2, numpy'],capture_output=True).returncode == 0:
                    client.upload(mixed,'silhouette.png',rgb_png(64,64))
                    client.post('scan',{'root':str(mixed)})
                    contour=client.post('segment',{'image':'silhouette.png','bbox':[.15,.15,.85,.85]})
                    assert len(contour['points'])>=3 and all(0<=v<=1 for point in contour['points'] for v in point)
                mixed_index = json.loads((mixed/'dataset.index.json').read_text())
                assert all(entry['path'].endswith(('.png','.jpg')) for entry in mixed_index['profiles']['annotations']['splits']['train'])
                assert {entry['path'] for entry in mixed_index['profiles']['media']['splits']['train']} >= {'document.txt','voice.wav'}
                if Path('/usr/bin/convert').exists() and Path('/usr/bin/tesseract').exists():
                    subprocess.run(['/usr/bin/convert','-size','640x180','xc:white','-font','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','-pointsize','48','-fill','black','-gravity','center','-annotate','0','HELLO DATASET',str(mixed/'ocr.png')], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    client.post('scan', {'root':str(mixed)})
                    ocr = client.post('load', {'image':'ocr.png'})['annotation']
                    assert ocr['prefill_source']=='tesseract' and len(ocr['entities']) >= 2
                    assert 'HELLO' in ocr['captions']['primary']
                    client.post('save', {'image':'ocr.png','annotation':ocr,'revision':None})
                print('PASS: multimodal import/load/save, Unicode text spans, audio/video segments, media index, ranges, collision and sidecar repair, backups and idempotence.')
                created = client.post('create', {'parent':temp,'name':'dataset-importé'})
                imported_root = Path(created['root'])
                assert imported_root.is_dir() and imported_root.parent == Path(temp)
                initial_index = json.loads((imported_root/'dataset.index.json').read_text())
                assert initial_index['producer'] == 'mimir.annotator'
                assert initial_index['profiles']['annotations']['splits'] == {'train':[], 'validation':[], 'test':[]}
                client.upload(imported_root, 'dataset.index.json', b'{}', expected=409)
                imported = client.upload(imported_root, 'chapitre 1/page.png', PNG)
                assert imported == {'relative_path':'chapitre 1/page.png','skipped':False}
                assert client.upload(imported_root, 'chapitre 1/page.png', PNG)['skipped']
                composer_sidecar = {'normalized':True,'boxes':[{'x1':.1,'y1':.2,'x2':.8,'y2':.9,'class_id':0,'label':'Masse'}]}
                client.upload(imported_root, 'chapitre 1/page.json', json.dumps(composer_sidecar).encode())
                composition = {'type':'medical_detector_dataset','class_names':['Masse'],'images':1}
                client.upload(imported_root, 'composition.mimir-meta', json.dumps(composition).encode())
                client.upload(imported_root, 'chapitre 1/masks/page_mask.png', PNG)
                imported_scan = client.post('scan', {'root':str(imported_root)})
                assert imported_scan['images'] == ['chapitre 1/page.png'] and imported_scan['annotated'] == []
                assert imported_scan['mask_links'] == {'chapitre 1/page.png':['chapitre 1/masks/page_mask.png']}
                converted = client.post('load', {'image':'chapitre 1/page.png'})
                converted_annotation = converted['annotation']
                assert converted_annotation['captions']['primary'] == 'Image annotée : Masse.'
                assert converted_annotation['entities'][0]['phrase'] == 'Masse'
                assert converted_annotation['entities'][0]['bbox'] == [.1,.2,.8,.9]
                converted_annotation['captions']['primary'] = 'Mammographie présentant une masse.'
                saved_composer = client.post('save', {'image':'chapitre 1/page.png','annotation':converted_annotation,
                                                       'revision':converted['revision']})
                stored_composer = json.loads((imported_root/'chapitre 1/page.json').read_text())
                assert stored_composer['boxes'] == [{'x1':.1,'y1':.2,'x2':.8,'y2':.9,'class_id':0,'label':'Masse'}]
                assert stored_composer['captions']['primary'] == 'Mammographie présentant une masse.'
                dataset_index = json.loads((imported_root/'dataset.index.json').read_text())
                assert dataset_index['schema'] == 'mimir.dataset_index' and dataset_index['version'] == 1
                assert dataset_index['default_profile'] == 'annotations'
                indexed = dataset_index['profiles']['annotations']
                assert indexed['format'] == 'annotated_images_v1' and indexed['split_policy'] == 'all_train'
                assert indexed['class_names'] == ['Masse']
                assert indexed['splits']['validation'] == [] and indexed['splits']['test'] == []
                assert len(indexed['splits']['train']) == 1
                indexed_image = indexed['splits']['train'][0]
                assert indexed_image['path'] == 'chapitre 1/page.png'
                assert indexed_image['annotation']['path'] == 'chapitre 1/page.json'
                assert indexed_image['annotation']['format'] == 'mimir_annotation'
                assert indexed_image['mask']['path'] == 'chapitre 1/masks/page_mask.png'
                for asset in [indexed_image, indexed_image['annotation'], indexed_image['mask']]:
                    content = (imported_root/asset['path']).read_bytes()
                    assert asset['bytes'] == len(content)
                    assert asset['sha256'] == hashlib.sha256(content).hexdigest()
                if os.environ.get('MIMIR_BIN'):
                    lua = Path(temp)/'index-loader.lua'
                    lua.write_text('local root = '+json.dumps(str(imported_root),ensure_ascii=False)+'\n'+
                        'local ok,n=Mimir.Dataset.load(root,1,1,2);assert(ok,n);assert(n==1)\n'+
                        'local item,e=Mimir.Dataset.get(1,true);assert(item,e)\n'+
                        'assert(item.dataset_metadata.format=="annotated_images_v1")\n'+
                        'assert(item.text=="Mammographie présentant une masse.")\n'+
                        'assert(item.annotation.boxes[1].class_id==0)\n'+
                        'assert(#item.image==3)\nprint("ANNOTATOR_NATIVE_INDEX_OK")\n')
                    result = subprocess.run([os.environ['MIMIR_BIN'],'--lua',str(lua)],
                        capture_output=True,text=True,timeout=60)
                    assert result.returncode == 0 and 'ANNOTATOR_NATIVE_INDEX_OK' in result.stdout, result.stdout+result.stderr
                # A rescan preserves manually assigned partitions and additional profiles.
                partitioned = copy.deepcopy(dataset_index)
                partitioned['profiles']['annotations']['splits']['validation'] = partitioned['profiles']['annotations']['splits']['train']
                partitioned['profiles']['annotations']['splits']['train'] = []
                (imported_root/'dataset.index.json').write_text(json.dumps(partitioned))
                client.post('scan', {'root':str(imported_root)})
                preserved = json.loads((imported_root/'dataset.index.json').read_text())
                assert preserved['profiles']['annotations']['splits']['train'] == []
                assert len(preserved['profiles']['annotations']['splits']['validation']) == 1
                (imported_root/'dataset.index.json').write_text(json.dumps(dataset_index))
                # Keep indexes belonging to another tool intact.
                foreign = Path(temp)/'foreign';foreign.mkdir();(foreign/'sample.png').write_bytes(PNG)
                foreign_index = b'{"schema":"mimir.dataset_index","version":1,"producer":"other"}'
                (foreign/'dataset.index.json').write_bytes(foreign_index)
                foreign_scan = client.post('scan', {'root':str(foreign)})
                assert any('autre outil' in warning for warning in foreign_scan['warnings'])
                assert (foreign/'dataset.index.json').read_bytes() == foreign_index
                linked = Path(temp)/'linked-index';linked.mkdir();(linked/'sample.png').write_bytes(PNG)
                (linked/'dataset.index.json').symlink_to(foreign/'dataset.index.json')
                client.post('scan', {'root':str(linked)}, expected=409)
                assert (foreign/'dataset.index.json').read_bytes() == foreign_index
                client.post('scan', {'root':str(imported_root)})

                assert (imported_root/'composition.mimir-meta').is_file()
                client.post('scan', {'root':str(imported_root)})
                client.upload(imported_root, 'chapitre 1/page.png', PNG+b'changed', 409)
                client.upload(imported_root, '../outside.png', PNG, 403)
                client.upload(imported_root, 'notes.txt', PNG, 400)
                client.upload(imported_root, 'auth.png', PNG, 403, token='invalid')
                client.post('create', {'parent':temp,'name':'dataset-importé'}, expected=409)
                client.post('create', {'parent':temp,'name':'../escape'}, expected=400)
                imported_scan = client.post('scan', {'root':str(imported_root)})
                assert imported_scan['images'] == ['chapitre 1/page.png']
                assert client.post('scan', {'root':str(root)})['images'] == ['animals/dog.png','portraits/second.png','portraits/étoile.PNG']
                scanned = client.post('scan', {'root': str(root)})
                assert len(scanned['images']) == 3 and len(scanned['warnings']) == 1
                broken_image = root / 'animals/broken.png'
                broken_sidecar = root / 'animals/broken.json'
                broken_image.write_bytes(PNG)
                broken_sidecar.write_text('{"invalid":true}')
                rescanned = client.post('scan', {'root':str(root)})
                assert 'animals/broken.png' not in rescanned['images']
                assert any('animals/broken.png' in warning and 'image ignorée' in warning for warning in rescanned['warnings'])
                broken_image.unlink()
                broken_sidecar.unlink()
                scanned = client.post('scan', {'root':str(root)})
                assert len(scanned['images']) == 3
                relative = 'portraits/étoile.PNG'
                loaded = client.post('load', {'image': relative})
                assert loaded['revision'] is None and not loaded['exists']
                a = loaded['annotation']
                a['captions']['primary'] = 'Une femme près d’une fenêtre, éclairée par le soleil.'
                a['captions']['alternatives'] = ['Un portrait baigné de lumière.']
                a['identity'] = {'name':'Sakura Haruno','work':'Naruto'}
                a['entities'] = [{'id':'person_1','phrase':'une femme','role':'primary_subject','bbox':[.1,.2,.5,.9],
                                  'mask':{'type':'polygon','points':[[.1,.2],[.5,.2],[.5,.9],[.1,.9]]},
                                  'track':{'id':'chapter-asha','name':'Asha'}},
                                 {'id':'window_1','phrase':'une fenêtre','role':'object','bbox':[.6,0,1,1]}]
                a['entities'].append({'id':'floor_1','phrase':'sol en pierre','role':'background',
                                      'mask':{'type':'polygon','points':[[0,.75],[1,.75],[1,1],[0,1]]}})
                a['entities'].append({'id':'text_1','phrase':'texte dans une bulle','role':'text',
                                      'mask':{'type':'polygon','points':[[.2,.1],[.5,.1],[.5,.2],[.2,.2]]},
                                      'ocr':{'text':'こんにちは','translation':'Bonjour','source_language':'ja','target_language':'fr','tags':['dialogue','salutation']}})
                a['attributes'] = [{'entity':'person_1','property':'hair_color','value':'black'}]
                a['relations'] = [{'subject':'person_1','predicate':'near','object':'window_1'},
                                  {'subject':'person_1','predicate':'on','object':'floor_1'}]
                a['custom_metadata'] = {'preserved': True}
                a['entities'][0]['skeleton'] = {'name':'humain', 'points':[
                    {'name':'hanche','position':[.3,.6],'parent':None,'role':'articulation majeure'},
                    {'name':'tête','position':[.3,.2],'parent':'hanche','role':'tête'},
                    {'name':'bras gauche','position':None,'parent':'hanche'}]}

                a['entities'][0]['skeleton']['points'].append({'name':'main test','parent':'bras gauche','role':'saisie','marker':'hand','position':[.4,.4],
                    'direction':{'from':[.35,.45],'to':[.45,.35]}})
                a['entities'][0]['skeleton']['points'][1]['entities'] = ['person_1','window_1','floor_1']
                a['entities'][0]['skeleton']['edges'] = [{'from':'tête','to':'bras gauche','label':'articulation'}]
                saved = client.post('save', {'image':relative, 'annotation':a, 'revision':None})
                assert (root / 'portraits/étoile.json').exists()
                assert json.loads((root / 'portraits/étoile.json').read_text()) == a
                reloaded = client.post('load', {'image':relative})
                assert reloaded['annotation'] == a and reloaded['revision'] == saved['revision']
                # Per-limb support types are explicit, optional metadata and
                # survive the real save/load route without changing geometry.
                for stance in ['digitigrade', 'plantigrade', 'unguligrade']:
                    typed = copy.deepcopy(a)
                    typed['entities'][0]['skeleton']['points'][-1]['stance'] = stance
                    typed_saved = client.post('save', {'image':relative,'annotation':typed,'revision':saved['revision']})
                    typed_loaded = client.post('load', {'image':relative})
                    assert typed_loaded['annotation'] == typed
                    saved = client.post('save', {'image':relative,'annotation':a,'revision':typed_saved['revision']})
                    assert 'stance' not in client.post('load', {'image':relative})['annotation']['entities'][0]['skeleton']['points'][-1]
                for invalid_stance in ['onguligrade', '', 'unknown', None, 3, {}, []]:
                    bad = copy.deepcopy(a)
                    bad['entities'][0]['skeleton']['points'][-1]['stance'] = invalid_stance
                    client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                client.post('save', {'image':relative,'annotation':a,'revision':None}, 409)
                for mutation in ['position', 'duplicate', 'parent', 'name', 'shape', 'role']:
                    bad = copy.deepcopy(a)
                    skeleton = bad['entities'][0]['skeleton']
                    if mutation == 'position': skeleton['points'][0]['position'] = [1.1, .5]
                    if mutation == 'duplicate': skeleton['points'][1]['name'] = 'hanche'
                    if mutation == 'parent': skeleton['points'][1]['parent'] = 'absent'
                    if mutation == 'name': skeleton['name'] = ' '
                    if mutation == 'role': skeleton['points'][0]['role'] = 'invalid'
                    if mutation == 'shape': skeleton['points'][0]['position'] = [.5]
                    client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                for invalid in [None, {}, {'from':[.3,.4]}, {'from':[.3,.4],'to':[.3,.4]},
                                {'from':[-.1,.4],'to':[.4,.5]}, {'from':[.3,.4],'to':['.4',.5]},
                                {'from':[.3],'to':[.4,.5]}, {'from':[.3,.4],'to':[.4,1.1]}]:
                    bad=copy.deepcopy(a);bad['entities'][0]['skeleton']['points'][-1]['direction']=invalid
                    client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']},400)
                bad=copy.deepcopy(a);bad['entities'][0]['skeleton']['points'][-1]['marker']='invalid'
                client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']},400)
                bad=copy.deepcopy(a);bad['entities'][0]['skeleton']['points'][-1]['position']=None
                client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']},400)
                for mutation in ['unknown_entity','duplicate_entity','bad_edge','self_edge']:
                    bad = copy.deepcopy(a); skeleton = bad['entities'][0]['skeleton']
                    if mutation == 'unknown_entity': skeleton['points'][1]['entities'] = ['missing']
                    if mutation == 'duplicate_entity': skeleton['points'][1]['entities'] = ['person_1','person_1']
                    if mutation == 'bad_edge': skeleton['edges'][0]['to'] = 'missing'
                    if mutation == 'self_edge': skeleton['edges'][0]['to'] = 'tête'
                    client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                for mutation in ['mask_type','mask_point','mask_area']:
                    bad=copy.deepcopy(a)
                    if mutation=='mask_type':bad['entities'][2]['mask']['type']='bitmap'
                    if mutation=='mask_point':bad['entities'][2]['mask']['points'][0]=[-.1,.75]
                    if mutation=='mask_area':bad['entities'][2]['mask']['points']=[[0,.5],[.5,.5],[1,.5]]
                    client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                for mutation in ['track_without_mask','track_without_name','ocr_without_mask','ocr_empty_text','ocr_bad_tag']:
                    bad=copy.deepcopy(a)
                    if mutation=='track_without_mask':bad['entities'][0].pop('mask')
                    if mutation=='track_without_name':bad['entities'][0]['track']['name']=' '
                    if mutation=='ocr_without_mask':bad['entities'][3].pop('mask')
                    if mutation=='ocr_empty_text':bad['entities'][3]['ocr']['text']=' '
                    if mutation=='ocr_bad_tag':bad['entities'][3]['ocr']['tags']=['dialogue',' ']
                    client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                legacy = copy.deepcopy(a); del legacy['entities'][0]['skeleton']
                legacy_saved = client.post('save', {'image':relative,'annotation':legacy,'revision':saved['revision']})
                assert client.post('load', {'image':relative})['annotation'] == legacy
                saved = client.post('save', {'image':relative,'annotation':a,'revision':legacy_saved['revision']})

                bad = copy.deepcopy(a); bad['entities'][0]['bbox'] = [-.1,0,1,1]
                client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                bad = copy.deepcopy(a); bad['relations'][0]['object'] = 'missing'
                client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                bad = copy.deepcopy(a); bad['captions']['primary'] = None
                client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                bad = copy.deepcopy(a); bad['identity'] = {'name':'','work':''}
                client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                bad = copy.deepcopy(a); bad['identity'] = {'name':'Sakura Haruno','work':[]}
                client.post('save', {'image':relative,'annotation':bad,'revision':saved['revision']}, 400)
                client.post('load', {'image':'../outside.png'}, 403)
                client.post('load', {'image':'escape.png'}, 404)
                client.post('state', {}, 403, token='invalid')
                image = client.opener.open(base + '/api/image.php?image=portraits/second.png&dataset_root=' + urllib.parse.quote(str(root)))
                assert image.headers['Content-Type'] == 'image/png' and image.read() == PNG
                client.post('state', {'image':'portraits/second.png'})
                state = json.loads((root / '.annotation_state.json').read_text())
                assert state['last_image'] == 'portraits/second.png' and relative in state['annotated']
                fresh = Client(base)
                resumed = fresh.post('scan', {'root':str(root)})
                assert resumed['images'][resumed['resume_index']] == 'portraits/second.png'
                assert resumed['state']['last_annotation'] == relative and resumed['annotated'] == [relative]
                fresh.post('state', {'image':relative})
                resumed = Client(base).post('scan', {'root':str(root)})
                assert resumed['images'][resumed['resume_index']] not in resumed['annotated']
                assert resumed['identities']==[{'id':'chapter-asha','name':'Asha','images':[relative],'conflicting_names':[]}]
                broken = Path(temp) / 'broken'; broken.mkdir(); (broken / '.annotation_state.json').write_text('invalid')
                fresh.post('scan', {'root':str(broken)}, 400)
                assert fresh.post('load', {'image':relative})['annotation'] == a
                without_track = copy.deepcopy(a)
                del without_track['entities'][0]['track']
                removed_track = fresh.post('save', {'image':relative,'annotation':without_track,'revision':saved['revision']})
                refreshed = fresh.post('scan', {'root':str(root)})
                assert refreshed['identities'] == []
                saved = removed_track
                a = without_track
                # A conflicting existing JSON must never be replaced with a blank annotation.
                unrelated = root / 'animals/dog.json'; unrelated.write_text('{"foreign":true}')
                fresh.post('load', {'image':'animals/dog.png'}, 400)
                assert unrelated.read_text() == '{"foreign":true}'
                unrelated.unlink()
                (root / 'portraits/second.jpg').write_bytes(PNG)
                fresh.post('load', {'image':'portraits/second.png'}, 409)
                # A sidecar symlink cannot overwrite anything outside the selected root.
                target = Path(temp) / 'outside.json'; target.write_text('{"untouched":true}')
                (root / 'animals/dog.json').symlink_to(target)
                fresh.post('save', {'image':'animals/dog.png','annotation':a,'revision':None}, 409)
                assert target.read_text() == '{"untouched":true}'
                req = urllib.request.Request(base + '/', headers={'Host':'attacker.example'})
                try:
                    fresh.opener.open(req)
                    raise AssertionError('Foreign Host accepted')
                except urllib.error.HTTPError as exc:
                    assert exc.code == 403
                other = Path(temp) / 'other'; other.mkdir(); (other / 'dog.png').write_bytes(PNG)
                client.post('scan', {'root':str(other)})
                client.root = str(root)  # Simulate the stale tab sharing this session.
                client.post('load', {'image':relative}, 409)
                for path, digest in originals.items():
                    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
                assert not list(root.rglob('.annotation-tmp-*'))
                print('PASS: automatic native index creation/refresh, SHA-256, image/annotation/mask routing, foreign index preservation, dataset creation, image import/retry safety, recursive scan, UTF-8 sidecars, OCR, tracked identities, reload, polygon masks, metadata, normalized boxes, references, revisions, exact resume, CSRF, Host, traversal, symlinks, name collisions, scan rollback, dataset switch, unchanged images.')
            except Exception:
                log.seek(0)
                print(log.read().decode())
                raise
            finally:
                process.terminate()
                process.wait(timeout=5)
                ollama.shutdown()
                ollama.server_close()
                ollama_thread.join(timeout=5)


if __name__ == '__main__':
    main()
