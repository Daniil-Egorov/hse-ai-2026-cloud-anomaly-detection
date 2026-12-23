"""Exercise the running Docker API without printing credentials or JWTs."""
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from dotenv import dotenv_values

BASE='http://127.0.0.1:8000'

def call(path, method='GET', body=None, token=None):
    headers={}
    if body is not None:
        headers['Content-Type']='application/json'
    if token:
        headers['Authorization']='Bearer '+token
    request=urllib.request.Request(BASE+path,data=json.dumps(body).encode() if body is not None else None,headers=headers,method=method)
    with urllib.request.urlopen(request,timeout=30) as response:
        return response.status,json.load(response)

for attempt in range(30):
    try:
        assert call('/health')[0]==200
        break
    except (OSError,AssertionError):
        if attempt==29:
            raise
        time.sleep(1)
env=dotenv_values('.env')
_, credentials=call('/auth/token','POST',{'username':env['ADMIN_USERNAME'],'password':env['ADMIN_PASSWORD']})
token=credentials['access_token']
_, before=call('/history',token=token)
code, result=call('/forward','POST',json.loads(Path('examples/forward.json').read_text()),token)
assert code==201
expected=json.loads(Path('examples/expected.json').read_text())
assert all(abs(row['score']-score)<1e-12 for row,score in zip(result,expected['scores'],strict=True))
_, history=call('/history?limit=1',token=token)
assert history['total']==before['total']+2
assert call('/experiments',token=token)[1]['total']==34
assert call('/stats',token=token)[1]['requests']>=1
print('Docker/PostgreSQL smoke passed: health, login, exact model scores, history, experiments, stats.')
