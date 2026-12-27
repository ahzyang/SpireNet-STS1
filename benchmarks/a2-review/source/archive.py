"""Seal a local copy of this run only. No weights, environment or external publishing."""
from pathlib import Path
import hashlib,zipfile,re,sys
root=Path(__file__).resolve().parent
dest=root.parent/'SpireNet-A2-1798309765-report.zip'
digest=root/'SHA256SUMS.txt'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def files():
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p==digest or 'locks' in p.parts or '__pycache__' in p.parts:continue
        assert not p.is_symlink() and p.resolve().is_relative_to(root)
        assert p.suffix in {'.md','.json','.jsonl','.py','.png','.txt','.err','.log','.pid'}
        yield p
def validate():
    links=0
    for f in root.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',f.read_text('utf-8')):
            assert target.startswith('https://') or (f.parent/target).is_file(),target
            links+=1
    manifest={k:v for v,k in (line.split('  ',1) for line in digest.read_text('utf-8').splitlines())}
    assert manifest=={str(p.relative_to(root).as_posix()):sha(p) for p in files()}
    with zipfile.ZipFile(dest,'r') as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(manifest)+1
        for k,v in {**manifest,digest.name:sha(digest)}.items():
            assert hashlib.sha256(z.read('SpireNet-A2/'+k)).hexdigest()==v
    print('files, links, archive bytes, archive SHA256',len(manifest),links,dest.stat().st_size,sha(dest))
if __name__=='__main__':
    if sys.argv[1:]==['seal']:
        assert not digest.exists() and not dest.exists()
        plist=list(files())
        content=''.join(f'{sha(p)}  {p.relative_to(root).as_posix()}\n' for p in plist)
        with digest.open('x',encoding='utf-8',newline='\n') as f:f.write(content)
        with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for f in [*plist,digest]:z.write(f,'SpireNet-A2/'+f.relative_to(root).as_posix())
    validate()
