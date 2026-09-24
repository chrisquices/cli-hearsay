"""Place model data in signed LC_NOTE records outside the dyld-mapped segments."""
from pathlib import Path
import struct
import shutil
import subprocess


def package(host, dest, resources):
    image = bytearray(host.read_bytes())
    def read(fmt, offset):
        return struct.unpack_from('<'+fmt, image, offset)
    magic, cpu, _, kind, count, size = read('6I',0)
    if (magic,cpu,kind)!=(0xfeedfacf,0x100000c,2):
        raise ValueError('Expected a thin arm64 macOS executable')
    commands=[]
    pos=32
    for n in range(count):
        cmd,length=read('II',pos)
        commands.append((cmd,pos))
        if cmd==0x19 and image[pos+8:pos+24].rstrip(b'\0')==b'__LINKEDIT':
            linkedit=pos
        if cmd==0x1d:
            raise ValueError('Sign after adding the models')
        pos+=length
    base,=read('Q',linkedit+40)
    if pos!=32+size or any(image[pos:pos+40*len(resources)]):
        raise ValueError('Missing header space for LC_NOTE commands')
    locations={}
    off=base
    for name, path in resources.items():
        length=path.stat().st_size
        locations[path]=off
        struct.pack_into('<II16sQQ',image,pos,0x31,40,name.encode(),off,length)
        pos+=40
        off=(off+length+16383)&~16383
    struct.pack_into('<II',image,16,count+len(resources),pos-32)
    shift=off-base
    if len(image)+shift>=2**32:
        raise ValueError('Model payload exceeds 32-bit Mach-O code signature offset')
    struct.pack_into('<Q',image,linkedit+40,off)
    # Only the file offsets into the displaced link-edit table change.
    offsets={0x02:(8,16),0x0b:(32,40,48,56,64,72),0x80000034:(8,),0x80000033:(8,),0x26:(8,),0x29:(8,)}
    for cmd,position in commands:
        for field in offsets.get(cmd,()):
            at=position+field
            old,=read('I',at)
            if old>=base:
                struct.pack_into('<I',image,at,old+shift)
    with dest.open('xb') as out:
        out.write(image[:base])
        for path,offset in locations.items():
            out.seek(offset)
            with path.open('rb') as f:
                shutil.copyfileobj(f,out,4*1024*1024)
        out.seek(off)
        out.write(image[base:])
    dest.chmod(0o755)
    subprocess.run(['codesign','--sign','-','--timestamp=none',dest],check=True)
    subprocess.run(['codesign','--verify','--strict',dest],check=True)
