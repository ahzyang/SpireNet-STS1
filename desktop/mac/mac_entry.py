"""Apple silicon controller for an installed, running Steam client. No downloads or original game files."""
import argparse, contextlib, hashlib, json, os, platform, re, secrets, shutil, subprocess, sys, tempfile, time, traceback, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
TK=ROOT/'vendor/toolkit'
HOME=Path.home()
BASE=Path(os.environ.get('SPIRE_MAC_ROOT',HOME/'Library/Application Support/SpireNet Classroom'))
OUT=BASE/'records'
CONTROL=BASE/'control'
SEED=277343935992060
class SetupError(Exception): pass

def post(kind, message):
    print('@'+kind+' '+message,flush=True)

def cancelled():
    return bool(os.getenv('SPIRE_STOP')) and Path(os.environ['SPIRE_STOP']).is_file()

def fingerprint(path):
    with open(path,'rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()

def libraries(home):
    base=home/'Library/Application Support/Steam'
    roots=[base]
    for f in (base/'steamapps/libraryfolders.vdf',base/'config/libraryfolders.vdf'):
        if not f.is_file():continue
        for s in re.findall(r'"(?:path|\d+)"\s*"((?:[^"\\]|\\.)*)"',f.read_text('utf8',errors='replace'),re.I):
            p=Path(s.replace(r'\\','\\').replace(r'\"','"'))
            if p.is_absolute() and p not in roots:roots.append(p)
    return [d/'steamapps' for d in roots]

def discover(home):
    libs=libraries(home)
    game=mts=bm=None
    for lib in libs:
        acf=lib/'appmanifest_646570.acf'
        names=['SlayTheSpire','Slay the Spire']
        if acf.is_file():
            field=re.search(r'"installdir"\s*"([^"\\/]+)"',acf.read_text('utf8',errors='replace'),re.I)
            if field and field.group(1) not in ('.','..'):names.insert(0,field.group(1))
        for name in dict.fromkeys(names):
            folder=lib/'common'/name/'SlayTheSpire.app/Contents/Resources'
            if not game and (folder/'desktop-1.0.jar').is_file():game=folder.resolve()
        work=lib/'workshop/content/646570'
        m=work/'1605060445/ModTheSpire.jar'
        b=work/'1605833019/BaseMod.jar'
        if not mts and m.is_file():mts=m.resolve()
        if not bm and b.is_file():bm=b.resolve()
    if not game:raise SetupError('请在这台 Mac 的 Steam 中安装并启动一次《杀戮尖塔》一代，然后退出游戏。')
    if not mts:raise SetupError('未找到 ModTheSpire，请在 Steam 创意工坊订阅并等待下载完成。')
    if not bm:raise SetupError('未找到 BaseMod，请在 Steam 创意工坊订阅并等待下载完成。')
    return game,mts,bm

def validate_install(game,mts,bm):
    specs=json.loads((TK/'TARGET.json').read_text('utf8'))['files']
    for file,mod,version in ((mts,'ModTheSpire','3.30.3'),(bm,'BaseMod','5.56.0')):
        if fingerprint(file)!=specs[mod]['sha256']:
            raise SetupError(f'{mod} 文件与已验证的 {version} 版不一致，已停止。请核对 Steam 工坊下载。')
    desktop=game/'desktop-1.0.jar'
    try:
        with zipfile.ZipFile(desktop) as z:
            if 'com/megacrit/cardcrawl/core/CardCrawlGame.class' not in z.namelist():
                raise SetupError('游戏文件不完整，请在 Steam 验证一代游戏文件。')
    except zipfile.BadZipFile as exc:raise SetupError('无法读取游戏文件，请在 Steam 中验证游戏完整性。') from exc
    # Mac and Windows builds can have different package digests. Pin the Mac files for this session.
    # Version alignment is additionally checked against every real game state by Online.
    java=game/'jre/bin/java';rt=game/'jre/lib/rt.jar'
    if not java.is_file() or not rt.is_file() or not os.access(java,os.X_OK):
        raise SetupError('未找到 Steam 游戏自带的 Java 8，请在 Steam 中验证游戏文件。')
    env={k:v for k,v in os.environ.items() if k.upper() not in ('CLASSPATH','_JAVA_OPTIONS','JAVA_TOOL_OPTIONS','JDK_JAVA_OPTIONS')}
    try:p=subprocess.run([str(java),'-version'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,timeout=25)
    except (OSError,subprocess.TimeoutExpired) as e:
        raise SetupError('游戏自带的 Java 无法运行。请先启动一次 Mac 原版游戏，按系统提示安装 Rosetta。') from e
    print(p.stdout.decode('utf8','replace')[:380],flush=True)
    if p.returncode or b'1.8.' not in p.stdout:
        raise SetupError('游戏自带的 Java 8 启动失败，请检查原版游戏及 Rosetta。')
    frozen={k:dict(bytes=p.stat().st_size,sha256=fingerprint(p)) for k,p in [('desktop-1.0.jar',desktop),('jre_java',java),('jre_rt',rt)]}
    print('Installed Mac files for this session:',json.dumps(frozen),flush=True)
    return frozen

def process_state():
    result=subprocess.run(['/bin/ps','-ax','-o','comm='],capture_output=True,text=True,errors='replace',timeout=12,check=True)
    return {Path(line.strip()).name.lower() for line in result.stdout.splitlines()}

def steam_ready():
    names=process_state()
    if 'slaythespire' in names:raise SetupError('请先退出正在运行的原版游戏，再点「重新实战」。')
    if not names.intersection({'steam','steam_osx','steam_osx_arm64','steam_osx_x86_64'}):
        post('status','正在打开 Steam，请确认已登录。')
        r=subprocess.run(['/usr/bin/open','-b','com.valvesoftware.steam'],capture_output=True,timeout=15)
        if r.returncode:raise SetupError('未找到 Steam，请先在这台 Mac 上安装 Steam 并登录。')
        for _ in range(40):
            if cancelled():raise InterruptedError()
            time.sleep(1)
            if process_state().intersection({'steam','steam_osx','steam_osx_arm64','steam_osx_x86_64'}):
                time.sleep(3)
                return
        raise SetupError('请先完成 Steam 登录，确保客户端正在运行后重试。')

def write_session(root,game,mts,bm,macfiles):
    wd=root/'game'
    (wd/'mods').mkdir(parents=True)
    (root/'profiles').mkdir()
    for path in (game,mts,bm):
        if wd.resolve().is_relative_to(path):raise SetupError('临时目录冲突，已停止。')
    # Native MTS reads from its working directory. Link the installed application and JRE
    # without duplicating either, keep all saves and preferences in the private directory.
    (wd/'SlayTheSpire.app').symlink_to(game.parents[1],target_is_directory=True)
    (wd/'jre').symlink_to(game/'jre',target_is_directory=True)
    (wd/'bridge-python').symlink_to(Path(sys.executable).resolve())
    (wd/'mods/BaseMod.jar').symlink_to(bm)
    (wd/'mods/CommunicationMod.jar').symlink_to(TK/'vendor/dl/CommunicationMod.jar')
    cfg=root/'sts.config.json'
    cfg.write_text(json.dumps(dict(steam_game_dir=str(game),steam_workshop_dir=str(mts.parents[1]),
                                  base_mod=str(bm),truth_dir=str(root),mac_files=macfiles)),'utf8')
    os.environ.update(SPIRE_SESSION=str(root),STS_CONFIG=str(cfg))

@contextlib.contextmanager
def sandbox():
    post('status','正在检查 Steam、游戏与创意工坊模组…')
    steam_ready()
    game,mts,bm=discover(HOME)
    macfiles=validate_install(game,mts,bm)
    if cancelled():raise InterruptedError()
    post('status','已找到 BaseMod 和 ModTheSpire，正在建立独立测试档…')
    with tempfile.TemporaryDirectory(prefix='session-',dir=BASE,ignore_cleanup_errors=True) as temp:
        root=Path(temp).resolve()
        if root.parent!=BASE.resolve():raise SetupError('无法建立演示目录。')
        write_session(root,game,mts,bm,macfiles)
        from oracle import launch,make_profile
        if launch.GAME_DIR.resolve()!=root/'game' or launch.INSTALL.resolve()!=game:raise SetupError('独立测试目录校验失败。')
        launch.verify_target()
        make_profile.main([])
        try:yield
        finally:
            err=root/'game/communication_mod_errors.log'
            if err.is_file() and err.stat().st_size:shutil.copyfile(err,OUT/f'bridge-{time.time_ns()}.log')

def setup_environment():
    BASE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True); CONTROL.mkdir(exist_ok=True)
    sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(TK),str(TK/'bindings'),str(ROOT/'build')]
    os.environ.update(SPIRE_OUTPUT=str(OUT),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='2',OMP_WAIT_POLICY='PASSIVE',PYTHONUTF8='1',
                      PYTHONDONTWRITEBYTECODE='1',STS_ENGINE='core')
    for key in ('STS_CONFIG','SPIRE_SESSION','JAVA_TOOL_OPTIONS','_JAVA_OPTIONS','JDK_JAVA_OPTIONS','CLASSPATH'):
        os.environ.pop(key,None)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['live','protocol','check'])
    parser.add_argument('--speed',type=int,choices=range(1,5),default=3)
    parser.add_argument('--asc',type=int,choices=range(21),default=10)
    parser.add_argument('--fixed',action='store_true')
    args=parser.parse_args()
    setup_environment()
    if sys.platform!='darwin' or platform.machine()!='arm64':raise SetupError('本应用需要运行 macOS 14 或更新版本的 Apple 芯片 Mac。')
    model=json.loads((ROOT/'models.json').read_text('utf8'))['T']
    path=ROOT/'weights'/model['file']
    if fingerprint(path)!=model['sha256']:raise SetupError('教师模型校验失败，请重新解压应用。')
    seed=SEED if args.fixed or args.mode=='protocol' else secrets.randbelow(2**48-1)+1
    for f in (ROOT/'build/sts_replay',ROOT/'build/sts_env.cpython-312-darwin.so'):
        if not f.is_file() or not os.access(f,os.X_OK):raise SetupError('计算组件缺失或不可执行，请用 Mac 自带的归档实用工具解压。')
    print('SpireNet · Apple silicon',platform.mac_ver()[0],sys.version.split()[0],args.mode,seed,flush=True)
    with (sandbox() if args.mode!='protocol' else contextlib.nullcontext()):
        post('status','正在加载 Apple 芯片版推理环境和 4M 教师模型…')
        import torch,numpy,sts_env,live
        print('torch',torch.__version__,'numpy',numpy.__version__,'OBS',sts_env.OBS_VERSION,flush=True)
        if args.mode=='check':
            from demo_runtime import build
            from oracle import launch
            from spire1.train import restore
            from verify import env_replay as er
            torch.set_num_threads(2)
            net,ck=restore(path)
            assert ck['samples']==model['samples']
            engine=er.Converter({'seed':SEED,'ascension':10,'character':'ironclad','final_act':False,'actions':[]},True)
            try:
                e=engine.module
                with torch.inference_mode():result=net(torch.tensor(e.observe())[None],torch.tensor(e.mask())[None])
                assert result['legal'].any() and build(launch).is_file()
            finally:engine.close()
            post('done','游戏、模组、模型推理与计算组件检查通过。请启动实战并确认第一场出牌。')
            return
        if cancelled():raise InterruptedError()
        sys.argv=['live.py','--seed',str(seed),'--asc',str(args.asc),'--greedy','--policy',str(path)]
        if args.mode=='live':sys.argv+=['--watch','--speed',str(args.speed)]
        live.main()

if __name__=='__main__':
    try:main()
    except (Exception,SystemExit) as exc:
        if isinstance(exc,SystemExit) and exc.code in (0,None):raise
        if cancelled():
            post('done','本次彩排已停止。');sys.exit(0)
        traceback.print_exc()
        msg=str(exc)
        if isinstance(exc,SetupError):pass
        elif 'DIFF' in msg:msg='游戏状态与模型预期不一致，已停止发送指令。可换一个种子重试。'
        elif 'Unable to find Mod ID' in msg or '缺少必需' in msg:msg='模组加载失败。请检查 Steam 工坊下载和游戏日志。'
        elif 'GameDied' in type(exc).__name__ or 'game process exited' in msg:msg='游戏已关闭或启动中断。请确认原版游戏能运行，查看记录中的 game.log。'
        elif 'PermissionError' in type(exc).__name__:msg='未能访问游戏库或临时目录，请检查 Steam 库的读取权限。'
        else:msg='本次运行未完成，请点「运行记录」查看日志。'+msg[:65]
        post('error',msg);sys.exit(1)
