"""Freeze the offline A1.1 inputs once. Does not enumerate any seeds or open the game."""
from swap_eval import *
import platform,importlib.metadata
def freeze():
    need(not any(x.exists() for x in (MAN,REG,BUD,PLAN)) and not any(OUT.iterdir()),'already registered or used')
    need(free()>=9*2**30 and sys.version_info[:2]==(3,12),'disk or environment')
    need(sys.executable.lower().endswith(r'spirenet-sts1-19m-633m\.venv19\scripts\python.exe'),'wrong environment')
    need(sha(PYD)=='e37ffcab7aecabf926069a3fa34d5ed3ed4575fe7c557b7c185d3e74620960a8','extension')
    for a,p in WEIGHTS.items():need(sha(p)==W[a] and p.stat().st_size=={'S':77818648,'T':17095650}[a],'weight')
    tests=LOG/'tests.txt'
    need('Ran 24 tests' in tests.read_text('utf8') and tests.read_text('utf8').strip().endswith('OK'),'tests')
    paths=[*R.glob('*.py'),*R.glob('*.md'),tests,*SRC.rglob('*'),*(R/'inputs').glob('*')]
    files={p.relative_to(R).as_posix():sha(p) for p in paths if p.is_file()}
    run_id=uuid.uuid4().hex
    m=dict(version='A1.1',run_id=run_id,offline=clock(),files=files,python=sys.version,executable=sys.executable,
        platform=platform.platform(),torch=importlib.metadata.version('torch'),numpy=np.__version__,openblas_threads=1,
        execution='fafd19fe80852d34f27471937e2fcca42db6004e',historical='5b9eb2fea8a3f1262424669f3d0194c550ff3913',
        simulator=sha(PYD),engine=ENGINE,weights=W,training_steps=0,cap=4096,protocol=sha(R/'protocol.md'),
        isolation='owner attestation including buffers + local range check, no external certification',
        ranges=[[1279998976,1280525311],[1309998976,1326778239]],batch=128,
        seed_rule='pilot:1280000000 formal:1310000000 + 2048*i + BE32(SHA256(ASCII A1|stage|i)[:4])%512',
        schedule='pilot 256x12, then rotate SS TT TS ST and optional TSS STS TST STT G M per block',
        tiers=[[8192,3072],[8192,0],[6144,0]],rule='first ceil(1.30*(nK+mF))+3600 <= 43020-elapsed',
        testing='TT-SS then TS-ST then Holm 5. Exploratory Holm 6. PCG64(581903), B=20000, circular L32',
        start='13,312 MiB commit / 4,608 MiB RAM checked before ROCm initialization; GPU rechecked before weights',
        stops='protocol sections 4-6. No CPU model, no training, max 4 token-verified memory recoveries, 43020+180 seconds')
    save(MAN,m)
    proof()
    save(REG,dict(manifest=sha(MAN),run_id=run_id,registered=clock(),version=m['version'],protocol=m['protocol']))
    print(run_id,sha(REG),len(files))
if __name__=='__main__':freeze()

