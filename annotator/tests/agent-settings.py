#!/usr/bin/env python3
"""Local HTTP configuration test with a mock Ollama; temporary datasets only."""
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from smoke import APP, Client, OllamaMock, PNG, rgb_png


def main():
    with tempfile.TemporaryDirectory(prefix='annotator-agents-') as directory:
        temporary = Path(directory)
        first, second = temporary/'first', temporary/'second'
        for root in (first, second):
            root.mkdir()
            (root/'image.png').write_bytes(PNG)
        sessions = temporary/'sessions'; sessions.mkdir()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0)); port = sock.getsockname()[1]
        ollama = ThreadingHTTPServer(('127.0.0.1',0),OllamaMock)
        worker = threading.Thread(target=ollama.serve_forever,daemon=True); worker.start()
        environment = dict(os.environ, ANNOTATOR_OLLAMA_URL=f'http://127.0.0.1:{ollama.server_port}')
        environment.pop('ANNOTATOR_VISION_MODEL',None)
        environment.pop('ANNOTATOR_VISION_CONTEXT',None)
        with tempfile.TemporaryFile() as log:
            php = subprocess.Popen([os.environ.get('PHP_BIN','php'),'-d',f'session.save_path={sessions}',
                '-S',f'127.0.0.1:{port}','-t',str(APP)],env=environment,stdout=log,stderr=log)
            try:
                for _ in range(100):
                    try: client = Client(f'http://127.0.0.1:{port}'); break
                    except OSError: time.sleep(.05)
                else: raise AssertionError('PHP server unavailable')
                initial = client.post('agents',{'list_models':True})
                assert initial['settings']['resize_height']==1024
                assert initial['models'] == ['qwen3-vl:2b','test-model:latest']
                assert 'Analyse attentivement' in initial['settings']['system_prompt']
                assert 'character.anatomy' in initial['settings']['system_prompt']
                client.post('agents',{'list_models':True,'url':'http://example.com'},400)
                client.post('scan',{'root':str(first)})
                before = json.loads((first/'dataset.index.json').read_text())
                settings = {**initial['settings'],'model':'test-model:latest','context':32768,
                    'system_prompt':'Consignes personnalisées.\nDeuxième ligne.','temperature':.3,'timeout':120,
                    'ocr_enabled':False,'pose_enabled':False,'resize_height':512}
                result = client.post('agents',{'settings':settings})
                assert result['persisted'] and result['settings']==settings
                saved = json.loads((first/'dataset.index.json').read_text())
                assert saved['annotator']['agent_settings']==settings
                assert saved['profiles']==before['profiles']
                client.post('detect',{'image':'image.png'})
                assert OllamaMock.requests[-1]['system']==settings['system_prompt']
                assert OllamaMock.requests[-1]['model']==settings['model']
                for invalid in [0,1025,'512',512.5]:
                    client.post('agents',{'settings':{'resize_height':invalid}},400)
                assert client.post('agents',{})['settings']['resize_height']==512
                large=rgb_png(2040,2880)
                (first/'large.png').write_bytes(large)
                for payload in [{'image':'large.png'}, {'image':'large.png',
                        'image_data':'data:image/png;base64,'+base64.b64encode(large).decode()}]:
                    detected=client.post('detect',payload)['annotation']
                    assert (detected['width'],detected['height'])==(2040,2880)
                    person=next(entity for entity in detected['entities'] if entity['phrase']=='Une personne')
                    assert person['bbox']==[.1,.1,.5,.9]
                    pixels=[value*(2040 if axis%2==0 else 2880) for axis,value in enumerate(person['bbox'])]
                    assert pixels==[204.,288.,1020.,2592.],pixels
                    sent=base64.b64decode(OllamaMock.requests[-1]['images'][0])
                    dimensions=json.loads(subprocess.check_output([os.environ.get('PHP_BIN','php'),'-r',
                        '$s=getimagesizefromstring(stream_get_contents(STDIN));echo json_encode([$s[0],$s[1]]);'],input=sent))
                    assert dimensions==[363,512], dimensions
                assert (first/'large.png').read_bytes()==large
                (first/'large.png').unlink()

                assert client.post('scan',{'root':str(second)})['vision_resize_height']==1024
                assert client.post('agents',{})['settings']==initial['settings']
                client.post('agents',{'settings':{'model':'qwen3-vl:2b'}})
                client.post('scan',{'root':str(first)})
                assert client.post('agents',{})['settings']==settings
                # Fresh cookie/session and a rescan must restore the index settings.
                fresh = Client(f'http://127.0.0.1:{port}')
                assert fresh.post('scan',{'root':str(first)})['vision_resize_height']==512
                assert fresh.post('agents',{})['settings']==settings
                # An index from another producer retains its data and producer.
                external = json.loads((first/'dataset.index.json').read_text())
                external['producer']='another.tool'; external['other_metadata']={'keep':True}
                (first/'dataset.index.json').write_text(json.dumps(external))
                fresh.post('agents',{'settings':{'context':16384}})
                external_saved=json.loads((first/'dataset.index.json').read_text())
                expected={**external,'annotator':{'agent_settings':{**settings,'context':16384}}}
                assert external_saved==expected
                assert hashlib.sha256((first/'image.png').read_bytes()).digest()==hashlib.sha256(PNG).digest()
                print('PASS: Ollama models, actual editable default system prompt, transmitted edits, dataset index persistence, fresh session, dataset isolation, preserved external index; custom resize height applied to actual Ollama images; bounding boxes retain original-image coordinates.')
            except BaseException:
                log.seek(0); print(log.read().decode(errors='replace')); raise
            finally:
                php.terminate(); php.wait(timeout=10)
                ollama.shutdown(); ollama.server_close(); worker.join(timeout=5)


if __name__ == '__main__':
    main()
