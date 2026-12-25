import json

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def require(ok, msg):
    if not ok:
        raise ValueError(msg)
