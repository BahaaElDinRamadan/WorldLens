import heapq
import re
import time
import numpy as np

def words(s):
    return set(re.findall(r'\w+',s.casefold(),flags=re.UNICODE))

def retrieve(db, analyzer, device, question, mode='search', minutes=30, since=None, until=None, k=3):
    lower = max(time.time()-minutes*60, since or 0)
    if mode in ('live', 'recent'):
        limit = 1 if mode == 'live' else k
        frames = db.frames(device, lower, until, limit, camera_only=(mode == 'live'))
        return [{**frame, 'score': None} for frame in frames]
    frames = db.frames(device, lower, until, limit=None)
    qvec = analyzer.encode(question)
    qw = words(question)
    for f in frames:
        fw = words(f['text'])
        lexical = len(qw & fw) / max(1,len(qw))
        score = lexical
        if qvec is not None and f['embedding'] is not None and len(qvec)==len(f['embedding']):
            score = .8*max(0,float(np.dot(qvec,f['embedding']))) + .2*lexical
        f['score'] = round(score,4)
    ranked = heapq.nlargest(k, frames, key=lambda f: (f['score'], f['ts']))
    return [f for f in ranked if f['score'] >= (0.20 if qvec is not None else 0.08)]
