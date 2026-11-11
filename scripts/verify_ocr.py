"""Generate labelled OCR fixtures and report actual recognition; downloads nothing."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.ocr import configure, read_label

SAMPLES = {
    'en': 'Dear students\nPlease read the text\nThank you for your cooperation',
    'fr': 'Bonjour les étudiants\nVeuillez lire le texte\nMerci pour votre coopération',
    'ar': 'مرحبا بكم في الجامعة\nيرجى قراءة هذا النص\nشكرا لتعاونكم',
}


def render(text, language, target):
    if language == 'ar' and not features.check_feature('raqm'):
        if os.name != 'nt':
            raise RuntimeError('Arabic fixture rendering requires Pillow RAQM or Windows text shaping.')
        # GDI+ shapes Arabic and places words in RTL order; Pillow BASIC does neither.
        encoded = base64.b64encode(text.encode('utf-8')).decode('ascii')
        destination = str(target.resolve()).replace("'", "''")
        script = f"""
Add-Type -AssemblyName System.Drawing
$bitmap = New-Object System.Drawing.Bitmap 1050,330
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$graphics.Clear([System.Drawing.Color]::White)
$graphics.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
$font = New-Object System.Drawing.Font 'Tahoma',32
$format = New-Object System.Drawing.StringFormat
$format.FormatFlags = [System.Drawing.StringFormatFlags]::DirectionRightToLeft
$text = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{encoded}'))
$rect = New-Object System.Drawing.RectangleF 35,25,980,290
$graphics.DrawString($text,$font,[System.Drawing.Brushes]::Black,$rect,$format)
$bitmap.Save('{destination}',[System.Drawing.Imaging.ImageFormat]::Png)
$format.Dispose()
$font.Dispose()
$graphics.Dispose()
$bitmap.Dispose()
"""
        subprocess.run([
            'powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand',
            base64.b64encode(script.encode('utf-16le')).decode('ascii'),
        ], check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return
    image = Image.new('RGB', (1050, 330), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('C:/Windows/Fonts/tahoma.ttf' if os.name == 'nt' else 'DejaVuSans.ttf', 42)
    kwargs = {'direction': 'rtl', 'language': 'ar'} if language == 'ar' else {}
    draw.multiline_text((35, 25), text, font=font, fill='black', spacing=20, **kwargs)
    image.save(target)


def normalized(text):
    text = ''.join(c for c in unicodedata.normalize('NFC', text) if unicodedata.category(c) != 'Cf')
    return ' '.join(text.casefold().split())


def distance(first, second):
    previous = list(range(len(second) + 1))
    for index, char in enumerate(first, 1):
        row = [index]
        for other, item in enumerate(second, 1):
            row.append(min(row[-1] + 1, previous[other] + 1, previous[other - 1] + (char != item)))
        previous = row
    return previous[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-image', type=Path, action='append', default=[])
    parser.add_argument('--reuse-fixtures', action='store_true', help='Reuse previously rendered clear fixtures.')
    parser.add_argument('--output', type=Path, default=ROOT / '.test-runtime/ocr')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print('OCR:', configure(), flush=True)
    report = {'synthetic': [], 'real_public_photos': [], 'retained_camera_frames': []}
    for language, truth in SAMPLES.items():
        target = args.output / (language + '-clear.png')
        if not (args.reuse_fixtures and target.is_file()):
            render(truth, language, target)
        with Image.open(target) as original:
            original = original.convert('RGB')
            pixels = np.asarray(original, dtype=np.float32)
            gradient = np.linspace(.18, .65, original.width)[None, :, None]
            variants = {
                'clear': original,
                'small': original.resize((420, 132), Image.Resampling.LANCZOS),
                'skew': original.rotate(8, expand=True, fillcolor='white'),
                'sideways': original.rotate(90, expand=True, fillcolor='white'),
                'upside-down': original.rotate(180),
                'dim': Image.fromarray(np.uint8(pixels * gradient)),
                'blur': original.filter(ImageFilter.GaussianBlur(.9)),
            }
            for name, image in variants.items():
                path = args.output / f'{language}-{name}.png'
                image.save(path)
                started = time.perf_counter()
                result = read_label(image)
                error = distance(normalized(truth), normalized(result['text'])) / len(normalized(truth))
                row = {'language': language, 'variant': name, 'expected': truth,
                       'recognized': result['text'], 'character_error_rate': round(error, 3),
                       'milliseconds': round((time.perf_counter() - started) * 1000),
                       'status': result['status']}
                report['synthetic'].append(row)
                print(language, name, 'CER', row['character_error_rate'], row['milliseconds'], 'ms', flush=True)
    for name in ('deodorant', 'perfume'):
        path = ROOT / 'datasets/scene-samples' / (name + '.jpg')
        if path.is_file():
            with Image.open(path) as source:
                result = read_label(source)
            report['real_public_photos'].append({'image': name, 'recognized': result['text']})
    for path in args.camera_image:
        with Image.open(path) as source:
            started = time.perf_counter()
            result = read_label(source)
        report['retained_camera_frames'].append({
            'image': path.name, 'recognized': result['text'], 'status': result['status'],
            'milliseconds': round((time.perf_counter() - started) * 1000),
            'provenance': 'Existing camera-source frame; no new physical-phone session performed.',
        })
    report['notes'] = [
        'Generated text uses known labels, not photographs; CER normalizes whitespace and bidi controls.',
        'Public photos and retained camera frames are reported separately; no held-out accuracy claim.',
        'Extreme blur, missing pixels, handwriting and glare remain limitations.',
    ]
    output = args.output / 'results.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Report:', output, flush=True)


if __name__ == '__main__':
    main()
