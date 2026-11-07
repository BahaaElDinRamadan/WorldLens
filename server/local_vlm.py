"""Offline vision inference. Model weights stay warm between requests."""
import base64
import io
import json
import os
import sys
import time
from functools import lru_cache
from contextlib import redirect_stdout
from pathlib import Path
from .compute import inference_device


@lru_cache(maxsize=1)
def load_generative(model_path, device):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = {'longest_edge':512}
    processor.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation='eager').to(device).eval()
    return processor, model


def serve(connection):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    try:
        while True:
            request = connection.recv()
            try:
                connection.send((True, infer(request)))
            except Exception as exc:
                connection.send((False, type(exc).__name__ + ': ' + str(exc)[:300]))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


def infer(request):
    import torch
    from PIL import Image
    device = inference_device()
    torch.set_num_threads(4)
    model_path = Path(request['model'])
    started = time.perf_counter()
    config=json.loads((model_path/'config.json').read_text(encoding='utf-8'))
    if config.get('model_type') == 'clip':
        return classify(request,model_path,started,device)
    processor, model = load_generative(model_path, device)
    loaded = time.perf_counter()
    image = Image.open(io.BytesIO(base64.b64decode(request['image']))).convert('RGB')
    image.thumbnail((768,768))
    messages = [{'role':'user','content':[{'type':'image'}, {'type':'text','text':request['prompt']}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=prompt, images=[image], return_tensors='pt').to(device)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    text = processor.batch_decode(ids[:,inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
    return {'text':text, 'load_ms':round((loaded-started)*1000), 'inference_ms':round((time.perf_counter()-loaded)*1000)}


def classify(request,model_path,started,device):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    processor=CLIPProcessor.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
    model=CLIPModel.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False).eval().to(device)
    loaded=time.perf_counter()
    image=Image.open(io.BytesIO(base64.b64decode(request['image']))).convert('RGB')
    is_door=request['prompt'].startswith('Inspect the visible door')
    if is_door:
        candidates=[('open','a fully open door with an unobstructed doorway'),('closed','a closed door covering its doorway'),('partially open','a door partly open with a narrow gap between the door and frame'),('unknown','a scene without a clearly visible door'),('unknown','a reflective glass surface with an ambiguous door')]
    else:
        labels=['mirror','window','cushion or throw pillow','hanging clothes','door','bottle or container','chair','sofa','table','bed','sink','toilet','cabinet','person','an empty room','unidentifiable packaging']
        candidates=[(label,'a photo of '+label) for label in labels]
    inputs=processor(text=[prompt for _,prompt in candidates],images=image,return_tensors='pt',padding=True).to(device)
    with torch.inference_mode():
        outputs=model(**inputs)
    scores=(outputs.image_embeds@outputs.text_embeds.T)[0].tolist()
    ranked=sorted(zip(scores,candidates),reverse=True)
    top,label=ranked[0][0],ranked[0][1][0]
    margin=top-ranked[1][0]
    accepted=top>=.25 and margin>=.02
    text=(label if accepted else 'unknown')+'. Unverified image-text match.' if is_door else ('Possible main subject: '+label+'.' if accepted else 'Main subject unknown; image-text candidates are ambiguous.')
    return {'text':text,'load_ms':round((loaded-started)*1000),'inference_ms':round((time.perf_counter()-loaded)*1000),'candidate_scores':[{'label':p[0],'cosine':round(score,4)} for score,p in ranked], 'margin':round(margin,4), 'assessment':'uncalibrated zero-shot classification; not a generative VLM'}


def main():
    # Force offline inference even if a tokenizer file is missing.
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    request=json.loads(sys.stdin.read())
    with redirect_stdout(sys.stderr):
        result=infer(request)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    main()
