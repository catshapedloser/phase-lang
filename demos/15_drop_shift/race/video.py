"""Validate all native frames and compose a synchronized 60 fps film."""
from pathlib import Path
import csv
import struct
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

folder, output = map(Path, sys.argv[1:])
names = ['Phase', 'Rust', 'C++']
streams = [(folder / (n+'.raw')).open('rb') for n in ('phase','rust','cpp')]
data = []
for frame in range(480):
    pixels, times = [], []
    for stream in streams:
        pixels.append(stream.read(388800))
        times.append(struct.unpack('<QQQ', stream.read(24)))
    if pixels[0] != pixels[1] or pixels[1] != pixels[2]:
        raise ValueError(f'Frame {frame} differs')
    if len({t[2] for t in times}) != 1 or any(not 0 < t[0] <= t[1] for t in times):
        raise ValueError(f'Invalid telemetry at frame {frame}')
    if (times[0][2] >= 70) != (frame >= 374):
        raise ValueError('Unexpected victory timing')
    data.append(times)
for stream in streams:
    if stream.read(1):
        raise ValueError('Extra frames')
    stream.seek(0)
with output.with_suffix('.csv').open('w') as fh:
    writer = csv.writer(fh)
    writer.writerow(['frame','language','physics_ns','physics_and_render_ns','down_pct'])
    for i, row in enumerate(data):
        for lang, numbers in zip(names, row):
            writer.writerow([i, lang, *numbers])

def font(name, size):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/'+name+'.ttf', size)

title = font('Arial Black', 36)
small = font('Arial Bold', 20)
number = font('DIN Alternate Bold', 55)
label = font('Arial Bold', 18)
gold, paper, gray = '#ffbd53','#fff3d9','#adc0cb'
base = Image.new('RGB',(1920,640),'#101923')
d = ImageDraw.Draw(base)
d.text((26,31),'DROP SHIFT',font=small,fill=gold,anchor='lm')
d.text((1894,31),'APPLE M5 PRO     /     480 FRAMES     /     60 FPS PLAYBACK',font=label,fill=gray,anchor='rm')
d.line((26,59,1894,59),fill='#40505c',width=2)
for x,n in enumerate(names):
    left = x*640
    d.text((left+26,108), n, font=title, fill=paper, anchor='lm')
    for u,t in [(26,'OFFSCREEN FPS'),(257,'PHYSICS MS'),(451,'M CELLS/S')]:
        d.text((left+u,447),t,font=label,fill=gray,anchor='lm')
    if x:
        d.line((left,78,left,536),fill='#40505c',width=2)
d.line((26,552,1894,552),fill='#40505c',width=2)
d.text((960,595),'Same five cuts    /    Four physics steps per frame',font=small,fill=gray,anchor='mm')
cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
       '-s','1920x640','-r','60','-i','-','-c:v','libx264','-preset','fast',
       '-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
proc = subprocess.Popen(cmd,stdin=subprocess.PIPE)
for i, row in enumerate(data):
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    # Time the same 30 frame block for each lane. Export never enters the clock.
    block = data[i//30*30:i//30*30+30]
    for j,stream in enumerate(streams):
        im = Image.frombytes('RGB',(480,270),stream.read(388800))
        stream.read(24)
        x = j*640
        im = im.crop((0,36,480,237)).resize((632,265),Image.Resampling.NEAREST)
        canvas.paste(im,(x+4,150))
        fps = 30e9 / sum(r[j][1] for r in block)
        ms = sum(r[j][0] for r in block)/30e6
        rate = fps*4*94166/1e6
        for u, val, color in [(26,f'{fps:,.0f}',gold),(257,f'{ms:.3f}',paper),(451,f'{rate:,.0f}',paper)]:
            draw.text((x+u,499),val,fill=color,font=number,anchor='lm')
        draw.text((x+612,110),f'{row[j][2]}% DOWN',fill=gold,font=small,anchor='rm')
    cuts = sum(i>=t for t in [54,134,214,294,374])
    draw.text((26,595),f'CUTS    {cuts} / 5',font=small,fill=paper,anchor='lm')
    draw.text((1894,595),'CLEARED' if cuts==5 else 'GOAL    70%',font=small,fill=gold,anchor='rm')
    proc.stdin.write(canvas.tobytes())
proc.stdin.close()
if proc.wait():
    raise RuntimeError('Encoding failed')
print('480 matching frames. Encoded',output)
