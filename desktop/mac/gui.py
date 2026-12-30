"""Native AppKit progress window. Finder opens the live mode without an extra confirmation."""
from pathlib import Path
import datetime, os, queue, secrets, subprocess, sys, threading, traceback, fcntl
import objc
import AppKit as A
from Foundation import NSObject, NSTimer, NSProcessInfo, NSURL

BASE=Path(os.environ['SPIRE_MAC_ROOT'])
LOGS=BASE/'records';CONTROL=BASE/'control'
APP=Path(__file__).resolve().parent
LOGS.mkdir(exist_ok=True);CONTROL.mkdir(exist_ok=True)
NSProcessInfo.processInfo().setProcessName_('SpireNet')
app=A.NSApplication.sharedApplication()

def label(parent,rect,value,size=14,bold=False,muted=False):
    t=A.NSTextField.labelWithString_(value)
    t.setFrame_(rect);t.setFont_((A.NSFont.boldSystemFontOfSize_ if bold else A.NSFont.systemFontOfSize_)(size))
    t.setTextColor_((A.NSColor.secondaryLabelColor if muted else A.NSColor.labelColor)())
    t.setLineBreakMode_(0);t.setMaximumNumberOfLines_(3);t.setUsesSingleLineMode_(False)
    parent.addSubview_(t)
    return t

def monitor(args,stop,q,log):
    try:
        with log.open('w',encoding='utf8') as fp:
            env=dict(os.environ,SPIRE_STOP=str(stop))
            child=subprocess.Popen([sys.executable,'-I','-B','-u','-X','utf8',str(APP/'mac_entry.py'),*args],
                    cwd=str(APP),env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
            for text in child.stdout:
                fp.write(text);fp.flush()
                if text.startswith('@') or text.startswith('已暂停') or text.startswith('游戏种子'):
                    q.put(('line',text.strip()))
            rc=child.wait()
    except Exception as exc:
        traceback.print_exc()
        q.put(('line','@error 无法启动模型进程。'+str(exc)[:85]));rc=1
    q.put(('exit',rc))

class Control(NSObject):
    def applicationDidFinishLaunching_(self,notice):
        try:self.buildControls()
        except Exception:
            traceback.print_exc()
            app.stop_(None)

    @objc.python_method
    def buildControls(self):
        self.q=queue.Queue()
        self.busy=False;self.quitting=False;self.stopping=False
        self.win=A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0,0),(624,405)),1|2|4,2,False)
        self.win.setReleasedWhenClosed_(False)
        self.win.setDelegate_(self)
        self.win.setTitle_('SpireNet  ·  原版 AI 实战')
        self.win.center()
        v=self.win.contentView()
        icon=A.NSImage.alloc().initWithContentsOfFile_(os.environ['SPIRE_MAC_ICON'])
        if icon:
            app.setApplicationIconImage_(icon)
            iv=A.NSImageView.alloc().initWithFrame_(((25,307),(80,80)))
            iv.setImage_(icon);iv.setImageScaling_(3);v.addSubview_(iv)
        label(v,((115,351),(480,32)),'SpireNet',25,True)
        label(v,((116,319),(475,25)),'杀戮尖塔 Ⅰ    ·    铁甲战士    ·    4M 教师模型    ·    Apple 芯片',13,False,True)
        self.ind=A.NSProgressIndicator.alloc().initWithFrame_(((35,293),(554,8)))
        self.ind.setIndeterminate_(True);self.ind.setStyle_(0);v.addSubview_(self.ind)
        self.title=label(v,((34,242),(560,37)),'正在准备实战',21,True)
        self.detail=label(v,((35,178),(555,61)),'即将启动本机 Steam 原版游戏。',14)
        def picker(x,w,opts,default):
            p=A.NSPopUpButton.alloc().initWithFrame_pullsDown_(((x,137),(w,31)),False)
            p.addItemsWithTitles_(opts);p.selectItemAtIndex_(default);v.addSubview_(p);return p
        self.level=picker(30,142,['进阶  A'+str(i) for i in range(21)],10)
        self.speed=picker(184,144,[str(i)+' 倍速' for i in range(1,5)],2)
        self.seed=picker(340,253,['随机种子','课堂示例  ·  3I5MLEF4R0'],0)
        label(v,((35,87),(560,39)),'游戏窗口内按 F1–F4 调速，F5 暂停，F6 单步，F7 选牌暂停。\n部分 Mac 键盘需要同时按住 fn 键。',13,False,True)
        def button(x,w,title,action):
            b=A.NSButton.buttonWithTitle_target_action_(title,self,action)
            b.setFrame_(((x,24),(w,42)));v.addSubview_(b);return b
        self.logs=button(26,116,'运行记录','logs:')
        self.helpButton=button(145,110,'模组页面','mods:')
        self.verify=button(320,129,'检查环境','verify:')
        self.primary=button(450,148,'停止实战','toggle:')
        self.win.makeKeyAndOrderFront_(None)
        app.activateIgnoringOtherApps_(True)
        self.timer=NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(0.15,self,'tick:',None,True)
        self.begin('live')

    @objc.python_method
    def begin(self,mode):
        global dispatched
        if self.busy:return
        self.busy=True;self.stopping=False;self.final=False;self.mode=mode
        self.seedText=''
        self.primary.setTitle_('停止实战' if mode=='live' else '正在检查')
        self.primary.setEnabled_(mode=='live')
        for b in (self.verify,self.level,self.speed,self.seed):b.setEnabled_(False)
        self.ind.setIndeterminate_(True);self.ind.startAnimation_(self)
        self.title.setStringValue_('正在准备实战' if mode=='live' else '正在检查演示环境')
        self.detail.setStringValue_('请保持 Steam 登录，首次加载可能需要一些时间。')
        key=datetime.datetime.now().strftime('%Y%m%d-%H%M%S-')+secrets.token_hex(3)
        self.stop=CONTROL/(key+'.stop')
        log=LOGS/(key+'-'+mode+'.log')
        args=[mode,'--asc',str(self.level.indexOfSelectedItem()),'--speed',str(self.speed.indexOfSelectedItem()+1)]
        if self.seed.indexOfSelectedItem()==1:args.append('--fixed')
        threading.Thread(target=monitor,args=(args,self.stop,self.q,log),daemon=True).start()
        dispatched=True

    @objc.python_method
    def end(self):
        if not self.busy or self.stopping:return
        self.stop.touch();self.stopping=True
        self.primary.setEnabled_(False)
        self.title.setStringValue_('正在结束本次演示')
        self.detail.setStringValue_('正在关闭本次游戏窗口并保存记录。')

    @objc.IBAction
    def tick_(self,sender):
        for _ in range(240):
            try:kind,val=self.q.get_nowait()
            except queue.Empty:break
            if kind=='exit':
                self.busy=False
                self.ind.stopAnimation_(self)
                self.ind.setIndeterminate_(False)
                self.ind.setDoubleValue_(100.0 if val==0 else 0.0)
                self.primary.setEnabled_(True);self.primary.setTitle_('重新实战')
                for b in (self.verify,self.level,self.speed,self.seed):b.setEnabled_(True)
                if self.stopping:
                    self.title.setStringValue_('本次演示已停止')
                    self.detail.setStringValue_('可以更改进阶、速度和种子，再开始一局。')
                elif not self.final:
                    self.title.setStringValue_('请查看运行记录' if val else '本次演示已结束')
                    self.detail.setStringValue_('请查看最新日志，确认游戏与模组是否正常加载。')
                self.stop.unlink(missing_ok=True)
                if self.quitting:app.terminate_(None)
                continue
            if self.stopping:continue
            prefix,_,msg=val.partition(' ')
            if prefix=='@frame':
                s=msg.split()
                if len(s)==3:
                    self.title.setStringValue_('AI 实战中    ·    第 '+s[1]+' 层    ·    生命 '+s[2])
                    self.detail.setStringValue_(self.seedText+'\n已收到 '+str(int(s[0])+1)+' 个游戏状态。')
            elif prefix=='@status':self.detail.setStringValue_(msg)
            elif val.startswith('游戏种子'):self.seedText=val.split('，编号')[0]
            elif val.startswith('已暂停'):self.detail.setStringValue_(val)
            elif prefix in ('@done','@error'):
                self.final=True
                self.title.setStringValue_('需要处理' if prefix=='@error' else ('检查结束' if self.mode=='check' else '实战结束'))
                self.detail.setStringValue_(msg)

    @objc.IBAction
    def logs_(self,sender):
        A.NSWorkspace.sharedWorkspace().openURL_(NSURL.fileURLWithPath_(str(LOGS)))

    @objc.IBAction
    def mods_(self,sender):
        for key in ['1605060445','1605833019']:
            A.NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_('https://steamcommunity.com/sharedfiles/filedetails/?id='+key))

    @objc.IBAction
    def toggle_(self,sender):
        if self.busy:self.end()
        else:self.begin('live')

    @objc.IBAction
    def verify_(self,sender):
        self.begin('check')

    def windowShouldClose_(self,win):
        if self.busy:
            self.quitting=True;self.end()
        else:app.terminate_(None)
        return False

    def applicationShouldTerminate_(self,sender):
        if self.busy:
            self.quitting=True;self.end()
            return 0
        return 1

dispatched=False
def main():
    guard=open(CONTROL/'gui.lock','a+')
    try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        alert=A.NSAlert.alloc().init()
        alert.setMessageText_('SpireNet 已在运行')
        alert.setInformativeText_('请切回已打开的实战窗口。')
        alert.runModal()
        return True
    app.setActivationPolicy_(0)
    bar=A.NSMenu.alloc().init()
    item=A.NSMenuItem.alloc().init()
    bar.addItem_(item)
    menu=A.NSMenu.alloc().initWithTitle_('SpireNet')
    menu.addItemWithTitle_action_keyEquivalent_('退出 SpireNet','terminate:','q')
    bar.setSubmenu_forItem_(menu,item)
    app.setMainMenu_(bar)
    delegate=Control.alloc().init()
    app.setDelegate_(delegate)
    app.run()
    return dispatched
if __name__=='__main__':main()
