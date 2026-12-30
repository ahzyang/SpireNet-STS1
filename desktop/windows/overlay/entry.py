"""Private, network-free backend for the Windows classroom launcher."""
import argparse
import contextlib
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import tempfile
import time
import traceback
import winreg

ROOT = Path(__file__).resolve().parent
TOOL = ROOT/'vendor/toolkit'
DATA = Path(os.environ['LOCALAPPDATA'])/'SpireNetClassroom'
OUT = DATA/'records'
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT),str(TOOL),str(TOOL/'bindings'),str(ROOT/'build')]
os.environ.update(SPIRE_OUTPUT=str(OUT),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                  OMP_WAIT_POLICY='PASSIVE',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
MODELS = json.loads((ROOT/'models.json').read_text('utf8'))
class DemoError(Exception): pass

def post(kind, text):
    print('@'+kind, text, flush=True)

def weight(name):
    spec = MODELS[name]
    p = ROOT/'weights'/spec['file']
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=spec['sha256']:
            raise DemoError('模型文件校验失败，请重新解压完整的演示包。')
    return p

def reg(key, name):
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,'Software\\Valve\\Steam'+key) as k:
            return winreg.QueryValueEx(k,name)[0]
    except OSError:
        return None

def running():
    pid = reg('\\ActiveProcess','pid')
    if not pid: return False
    k = ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p
    handle=ctypes.c_void_p(k.OpenProcess(0x1000,False,int(pid)))
    if not handle: return False
    try:
        path=ctypes.create_unicode_buffer(32768)
        n=ctypes.c_ulong(len(path))
        return bool(k.QueryFullProcessImageNameW(handle,0,path,ctypes.byref(n)) and Path(path.value).name.lower()=='steam.exe')
    finally: k.CloseHandle(handle)

def steam():
    install = reg('', 'SteamPath')
    if not install: raise DemoError('未找到本机 Steam。可以直接使用离线模拟或实战复盘。')
    roots = [Path(install)]
    vdf=roots[0]/'steamapps/libraryfolders.vdf'
    if vdf.is_file():
        tokens=re.findall(r'"path"\s+"([^"]+)"',vdf.read_text('utf8',errors='replace'),re.I)
        roots.extend(Path(x.replace('\\\\','\\')) for x in tokens)
    libs=[p/'steamapps' for p in dict.fromkeys(roots)]
    games=[lib/'common/SlayTheSpire' for lib in libs if (lib/'common/SlayTheSpire/desktop-1.0.jar').is_file()]
    if not games: raise DemoError('未检测到 Steam 一代游戏。可以先运行离线模拟或打开复盘。')
    mods=[lib/'workshop/content/646570' for lib in libs]
    workshops=[p for p in mods if (p/'1605060445/ModTheSpire.jar').is_file() and (p/'1605833019/BaseMod.jar').is_file()]
    if not workshops: raise DemoError('请先在 Steam 安装 ModTheSpire 和 BaseMod，或直接选择离线模拟。')
    if not running(): raise DemoError('请先打开已登录的 Steam，再点一次启动实战。离线模拟可直接运行。')
    if reg('\\Apps\\646570','Running'): raise DemoError('游戏已经在运行。请先退出当前游戏，再启动演示。')
    return games[0].resolve(), workshops[0].resolve()

@contextlib.contextmanager
def sandbox():
    post('status','正在核对本机游戏与模组版本…')
    install,workshop = steam()
    with tempfile.TemporaryDirectory(prefix='session-', dir=DATA, ignore_cleanup_errors=True) as folder:
        path=Path(folder).resolve()
        if path.parent!=DATA.resolve() or not path.name.startswith('session-') or path.is_relative_to(install):
            raise DemoError('无法建立独立的演示目录。')
        game=path/'game'
        (game/'mods').mkdir(parents=True)
        (path/'profiles').mkdir()
        cfg=path/'sts.config.json'
        cfg.write_text(json.dumps(dict(steam_game_dir=str(install),steam_workshop_dir=str(workshop),truth_dir=str(path))),'utf8')
        os.environ.update(SPIRE_SESSION=str(path),STS_CONFIG=str(cfg))
        from oracle import launch,make_profile
        if launch.GAME_DIR.resolve()!=game or launch.TRUTH_ROOT.resolve()!=path or launch.INSTALL!=install:
            raise DemoError('独立测试目录校验未通过。')
        # ModTheSpire may receive no Workshop metadata in offline mode. Make the locally
        # installed library available in its supported private mod directory instead.
        shutil.copyfile(workshop/'1605833019/BaseMod.jar',game/'mods/BaseMod.jar')
        shutil.copyfile(TOOL/'vendor/dl/CommunicationMod.jar',game/'mods/CommunicationMod.jar')
        try:
            launch.verify_target()
        except launch.LaunchError as e:
            raise DemoError('游戏或模组版本不匹配，已停止启动。详情见运行记录。') from e
        make_profile.main([])
        try:
            yield
        finally:
            err=game/'communication_mod_errors.log'
            if err.is_file() and err.stat().st_size:
                shutil.copyfile(err,OUT/f'bridge-{time.time_ns()}.log')

def compare(seed,asc):
    post('status','正在加载课程定版模型…')
    import torch
    from spire1.evaluate import play
    from spire1.train import restore
    torch.set_num_threads(2)
    results=[]
    for n,desc in [('T','教师 4M'),('S','学生 19M')]:
        post('status',desc+' 正在用本机 CPU 计算这一局…')
        net, ck=restore(weight(n),'cpu')
        if ck['samples']!=MODELS[n]['samples'] or ck['args']['size']!=MODELS[n]['size']:
            raise DemoError('课程权重与模型不匹配。')
        ep,=play(net,[seed],'ironclad',asc,greedy=True)
        ep.update(model=n,sha256=MODELS[n]['sha256'])
        results.append(ep)
        del net,ck
        print(n,seed,asc,ep['floor'],ep['steps'],ep['won'],ep['truncated'],flush=True)
    stem='compare-'+str(time.time_ns())
    payload=json.dumps(results,ensure_ascii=False,separators=(',',':'))
    file=OUT/(stem+'.html')
    template=(ROOT/'comparison.html').read_text('utf8')
    view=json.dumps([dict(row,seed=str(seed)) for row in results],ensure_ascii=False,separators=(',',':'))
    file.write_text(template.replace('/*EPISODES*/',view.replace('<',r'\u003c')),'utf8')
    file.with_suffix('.json').write_text(payload,'utf8')
    post('open',file.name)
    post('done','模拟完成，教师到达第 %s 层，学生到达第 %s 层。'%(results[0]['floor'],results[1]['floor']))

def bridge(args,seed):
    watch=args.mode=='live'
    with (sandbox() if watch else contextlib.nullcontext()):
        label={'T':'4M 教师','S':'19M 学生'}[args.model]
        post('status',f'正在加载 {label}模型…')
        os.environ['SPIRENET_DEMO_MODEL']=args.model
        import live
        if os.environ.get('SPIRE_STOP') and Path(os.environ['SPIRE_STOP']).is_file():
            raise InterruptedError('操作已取消')
        sys.argv=['live.py','--seed',str(seed),'--asc',str(args.asc),'--greedy','--policy',str(weight(args.model))]
        if watch: sys.argv+=['--watch','--speed',str(args.speed)]
        live.main(args.model, label)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['compare','live','protocol','check'])
    p.add_argument('--asc',type=int,choices=range(21),default=10)
    p.add_argument('--speed',type=int,choices=range(1,21),default=3)
    p.add_argument('--model',choices=['T','S'],default='T')
    p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.seed is not None and not 1<=a.seed<2**64: raise DemoError('种子超出范围。')
    seed=a.seed or secrets.randbelow((1<<48)-1)+1
    OUT.mkdir(exist_ok=True,parents=True)
    print('mode',a.mode,'seed',seed,'asc',a.asc,'speed',a.speed,flush=True)
    if a.mode!='check': post('seed',str(seed))
    if a.mode=='compare': compare(seed,a.asc)
    elif a.mode=='check':
        for n in MODELS: weight(n)
        import numpy,torch,sts_env
        print('numpy',numpy.__version__,'torch',torch.__version__,'OBS',sts_env.OBS_VERSION)
        with sandbox():
            from oracle import launch
            from demo_runtime import build
            print('demo',build(launch).name)
            post('done','模型、Steam 一代与配套模组已通过检查。')
    else: bridge(a,seed)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        if os.environ.get('SPIRE_STOP') and Path(os.environ['SPIRE_STOP']).is_file():
            post('done','本次演示已停止。')
            sys.exit(0)
        traceback.print_exc()
        if isinstance(exc,DemoError): post('error',str(exc))
        elif 'DIFF' in str(exc): post('error','本体与模拟状态出现差异，已停止操作。可打开记录查看。')
        elif type(exc).__name__ in ('GameDied','DroppedReply') or '演示窗口已关闭' in str(exc):
            post('error','游戏窗口或连接已关闭。可以重新启动，或打开实战复盘。')
        else: post('error','运行未完成，请打开运行记录查看详情。也可直接打开实战复盘。')
        sys.exit(1)
