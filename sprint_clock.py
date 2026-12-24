"""Independent 12-hour wall-time stop for an isolated AMD run."""
import time,ctypes,sys,json,os
from pathlib import Path
from datetime import datetime
from training19 import locked
out=Path('results/sprint12h')
run=Path('checkpoints/a10_plus1')
def stamp(t):return datetime.fromtimestamp(t).astimezone().isoformat(timespec='seconds')
with locked(out/('last-clock.lock' if '--last' in sys.argv else 'resume-clock.lock' if '--resumed' in sys.argv else 'clock.lock')):
    p=out/'clock.json'
    if not p.exists():
        assert (run/'inheritance.json').is_file() and not (run/'DRAIN').exists() and not (run/'train.jsonl').exists()
        start=time.time()
        end=start+43200
        with p.open('x') as f:json.dump(dict(start=start,deadline=end,started=stamp(start),end=stamp(end),pid=os.getpid()),f,indent=2)
    end=json.loads(p.read_bytes())['deadline']
    print(stamp(time.time()),'Stop at',stamp(end),flush=True)
    wake=ctypes.windll.kernel32.SetThreadExecutionState
    if not wake(0x80000001):raise ctypes.WinError()
    try:
        limit=time.monotonic()+max(0,end-time.time())
        while time.time()<end and time.monotonic()<limit and not (out/'STOP').exists() and not (run/'DRAIN').exists():
            time.sleep(min(2,max(.05,end-time.time())))
        (run/'DRAIN').touch()
        print(stamp(time.time()),'Stop requested at the next safe boundary.',flush=True)
        for _ in range(240):
            if (out/'complete.json').exists():break
            time.sleep(2)
    finally:wake(0x80000000)
