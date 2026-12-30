"""Never launch a second game if the native UI has already dispatched the first one."""
from pathlib import Path
import datetime,os,subprocess,sys,traceback

here=Path(__file__).resolve().parent
base=Path(os.environ['SPIRE_MAC_ROOT'])
sys.path.insert(0,str(here))
def prompt(message,buttons):
    script='on run argv\n display alert "SpireNet" message (item 1 of argv) buttons '+buttons+'\n return button returned of result\nend run'
    return subprocess.run(['/usr/bin/osascript','-e',script,message],capture_output=True,text=True).stdout.strip()
def main():
    gui=None
    try:
        import gui
        if gui.main():return
    except Exception:
        traceback.print_exc()
        if gui is not None and getattr(gui,'dispatched',False):raise
    if prompt('控制窗口未能打开。可以按默认参数启动 AI 实战，结束时关闭游戏窗口。','{"取消","启动实战"}')!='启动实战':return
    (base/'records').mkdir(exist_ok=True)
    log=base/'records'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-direct-live.log')
    with log.open('w',encoding='utf8') as file:
        result=subprocess.run([sys.executable,'-I','-B','-u','-X','utf8',str(here/'mac_entry.py'),'live'],
                              stdout=file,stderr=subprocess.STDOUT,cwd=here)
    if result.returncode:
        errors=[x[7:] for x in log.read_text(encoding='utf8',errors='replace').splitlines() if x.startswith('@error ')]
        msg=errors[-1] if errors else '实战结束，详情请查看日志。'
        if prompt(msg,'{"关闭","查看日志"}')=='查看日志':subprocess.run(['/usr/bin/open','-R',str(log)])
if __name__=='__main__':main()
