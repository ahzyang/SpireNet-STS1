using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using Path = System.IO.Path;
using Brush = System.Windows.Media.Brush;

partial class Classroom {
    static readonly string Dir = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Home = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"SpireNetClassroom");
    static readonly string Records = Path.Combine(Home,"records");
    static readonly string Assets = Path.Combine(Dir,"演示资料");
    static readonly string Slides = Path.Combine(Dir,"课件");
    static readonly UTF8Encoding Utf8 = new UTF8Encoding(false);
    static Window ui;
    static bool busy, closeAfter, batch, stopping, inSession;
    static string action = "", signalPath="", openAfter="", last="", sessionLog="";
    static int asc=10, speed=3;
#if !SEED_PICK
    static int seed=0;
    static readonly string[] seeds = { "", "277343935992060", "62000002" };
    static readonly string[] seedTexts = { "随机种子", "实战复盘种子", "课堂示例种子" };
#endif
    static T Get<T>(string name) where T:FrameworkElement { return (T)ui.FindName(name); }
    static Button Btn(string name) { return Get<Button>(name); }
    static ComboBox Pick(string name) { return Get<ComboBox>(name); }
    static TextBlock Txt(string name) { return Get<TextBlock>(name); }
    static Brush Ink(string code) { return (Brush)new BrushConverter().ConvertFromString(code); }
    static void RunUI(Action a) {
        if (batch) return;
        if (ui.Dispatcher.CheckAccess()) a();
        else ui.Dispatcher.BeginInvoke(a);
    }
    static void Status(string text, bool error=false) {
        last = text;
        RunUI(delegate {
            Txt("Status").Text=text;
            Txt("Status").ToolTip=text;
            Txt("Status").Foreground=Ink(error?"#FFCD9F":"#C1D5E8");
            Get<Ellipse>("Signal").Fill=Ink(error?"#FF986F":busy?"#FFCB78":"#79D9B5");
        });
    }
    static void Reveal(string path) {
        try {
            if(!File.Exists(path) && !Directory.Exists(path)) throw new IOException("找不到文件，请完整解压演示包。");
            Process.Start(new ProcessStartInfo(path){UseShellExecute=true});
        } catch (Exception e) { Status("无法打开文件。"+e.Message,true); }
    }
    static string Deck() {
        if (!Directory.Exists(Slides)) return null;
        // Top-level decks supersede the archived draft, independent of copied timestamps.
        foreach (string root in new[]{Slides,Path.Combine(Slides,"备用")}) {
            if(!Directory.Exists(root)) continue;
            var newest = new DirectoryInfo(root).GetFiles()
                .Where(x=>!x.Name.StartsWith("~") && x.Length>0 && new[]{".pptx",".ppsx",".ppt"}.Contains(x.Extension.ToLowerInvariant()))
                .OrderByDescending(x=>x.LastWriteTimeUtc).ThenByDescending(x=>x.Name).FirstOrDefault();
            if(newest!=null) return newest.FullName;
        }
        return null;
    }
    static string Hash(string file) {
        using (var stream = File.OpenRead(file))
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-","").ToLowerInvariant();
    }
    static string Deploy(string file,string hash,string title) {
        string src=Path.Combine(Dir,"程序",file+".zip");
        if(!File.Exists(src)) throw new IOException("缺少 "+file+".zip，请先完整解压演示包。");
        Status("正在检查"+title+"…");
        if(Hash(src)!=hash) throw new InvalidDataException("文件校验失败，请重新解压 "+file+".zip。");
#if SPEED20
        using(var patch=file=="SpireNet"?OpenSpeedUpdate():null)
#endif
        using(var zip=ZipFile.OpenRead(src)) {
            var entries=zip.Entries.AsEnumerable();
            string cacheKey=hash;
#if SPEED20
            if(patch!=null) {
                entries=entries.Where(e=>!e.FullName.StartsWith("build/demo/",StringComparison.Ordinal) && patch.GetEntry(e.FullName)==null).Concat(patch.Entries).ToList();
                cacheKey=SpeedInfo.Digest+"-"+hash;
            }
#endif
            string folder=Path.Combine(Home,file+"-"+cacheKey.Substring(0,16));
            string marker=Path.Combine(folder,".ready");
            bool ready=File.Exists(marker) && File.ReadAllText(marker)==cacheKey;
            if(ready) {
                foreach(var key in entries) {
                    var f = new FileInfo(Path.Combine(folder,key.FullName));
                    if(!f.Exists || f.Length!=key.Length) {ready=false;break;}
                }
                if(ready) return folder;
            }
            string stage=folder+".prepare-"+Guid.NewGuid().ToString("N").Substring(0,8);
            Directory.CreateDirectory(stage);
            var watch=Stopwatch.StartNew();
            long sum=Math.Max(1,entries.Sum(x=>x.Length)), done=0;
            foreach(var item in entries) {
                var dest=Path.GetFullPath(Path.Combine(stage,item.FullName));
                if(!dest.StartsWith(stage+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("运行文件路径无效。");
                Directory.CreateDirectory(Path.GetDirectoryName(dest));
                item.ExtractToFile(dest);
                done+=item.Length;
                if(watch.ElapsedMilliseconds>160) {
                    Status("正在首次部署"+title+"　"+(100*done/sum)+"%");
                    watch.Restart();
                }
            }
            File.WriteAllText(Path.Combine(stage,".ready"),cacheKey,Utf8);
            if(Directory.Exists(folder)) Directory.Move(folder,folder+".old-"+DateTime.UtcNow.Ticks);
            Directory.Move(stage,folder);
            return folder;
        }
    }
    static void Line(string t) {
#if SEED_PICK
        if(t.StartsWith("@seed ")){DisplayRunSeed(t.Substring(6));return;}
        if(t=="@opening ready" || t=="@opening started"){
            RunUI(delegate{if(busy && !stopping && action=="live") OpeningStatus(t=="@opening ready");});
            return;
        }
#endif
#if SETTLEMENT
        if(t.StartsWith("@result ")){
            RunUI(delegate {
                if(!busy || stopping || action!="live")return;
                rateTimer.Stop();rateDirectory=null;
                Get<StackPanel>("RateBar").Visibility=Visibility.Collapsed;
                Btn("Check").Content="关闭结算";
                Get<ProgressBar>("Wait").Visibility=Visibility.Hidden;
                Status(t.Substring(8));
            });
            return;
        }
#endif
#if SPEED20
        if(t.StartsWith("@controls ")){ConnectSpeed(t.Substring(10));return;}
#endif
        if(t.StartsWith("@open ")) {
            string f=t.Substring(6);
            if(f==Path.GetFileName(f) && f.StartsWith("compare-") && f.EndsWith(".html"))
                openAfter=Path.Combine(Records,f);
        } else if(t.StartsWith("@status ") || t.StartsWith("@done ") || t.StartsWith("@error ")) {
            string msg=t.Substring(t.IndexOf(' ')+1);
            if (!stopping || !t.StartsWith("@status ")) Status(msg,t.StartsWith("@error "));
        } else if (t.StartsWith("@frame ") && !stopping) {
            string[] values=t.Split(' ');
            if(values.Length==4) {
                if(!inSession) {inSession=true;RunUI(delegate { Get<ProgressBar>("Wait").Visibility=Visibility.Hidden; });}
#if MODEL_PICK
                string player=ModelLabel();
#else
                string player="AI";
#endif
                Status(player+" 实战中　·　第 "+values[2]+" 层　·　生命 "+values[3]+"　·　已核对 "+(int.Parse(values[1])+1)+" 个状态");
            }
        }
    }
    static int Execute(string mode) {
        Directory.CreateDirectory(Records);
        string logName=DateTime.Now.ToString("yyyyMMdd-HHmmss-fff")+"-"+mode;
        sessionLog=Path.Combine(Records,logName+".log");
        using(var file=new StreamWriter(sessionLog,false,Utf8)) {
            file.AutoFlush=true;
            var log=TextWriter.Synchronized(file);
            try {
                string py=Deploy("runtime",BuildInfo.Runtime,"推理环境");
                string app=Deploy("SpireNet",BuildInfo.App,"模型与演示程序");
                if(stopping) return 2;
                Status("正在准备本机运行环境…");
                var info=new ProcessStartInfo(Path.Combine(py,"python.exe"));
                info.WorkingDirectory=app;
                info.Arguments="-I -B -u -X utf8 entry.py "+mode+" --asc "+asc+" --speed "+speed+(seed==0?"":" --seed "+seeds[seed]);
#if MODEL_PICK
                if(mode=="live" || mode=="protocol") info.Arguments+=" --model "+modelKey;
#endif
                info.EnvironmentVariables["SPIRE_STOP"]=signalPath;
                info.EnvironmentVariables["PATH"]=py+";"+Path.Combine(py,"DLLs")+";"+Environment.SystemDirectory+";"+Environment.GetFolderPath(Environment.SpecialFolder.Windows);
                info.UseShellExecute=false;
                info.CreateNoWindow=true;
                info.RedirectStandardOutput=true;info.RedirectStandardError=true;
                info.StandardOutputEncoding=Utf8;info.StandardErrorEncoding=Utf8;
#if STEAM_LOOKUP
                using(var lookup=new SteamLookup(Home)) {
                    if(mode=="check" || mode=="live") {
                        Status("正在确认 ModTheSpire 能否找到游戏和 Java…");
                        int code=lookup.Prepare(info,log);
                        if(code!=0){Status(lookup.Message,true);return code;}
                        if(stopping)return 2;
                    }
#endif
                using(var process=new Process{StartInfo=info}) {
                    process.OutputDataReceived+=(s,e)=>{if(e.Data!=null){log.WriteLine(e.Data);Line(e.Data);}};
                    process.ErrorDataReceived+=(s,e)=>{if(e.Data!=null)log.WriteLine(e.Data);};
                    process.Start();
                    process.BeginOutputReadLine();process.BeginErrorReadLine();
                    process.WaitForExit();
                    log.WriteLine("ExitCode="+process.ExitCode);
                    return process.ExitCode;
                }
#if STEAM_LOOKUP
                }
#endif
            } catch(Exception ex) { log.WriteLine(ex); throw; }
            finally { if(File.Exists(signalPath)) File.Delete(signalPath); }
        }
    }
    static void SetBusy(bool b) {
        busy=b;
        Get<Border>("Panel").Visibility=Visibility.Collapsed;
        foreach(string n in new[]{"Live","Compare","Options"}) Btn(n).IsEnabled=!b;
#if SEED_PICK
        ResetOpening();
#endif
#if MODEL_PICK
        Get<StackPanel>("Models").IsEnabled=!b;
#endif
#if SPEED20
        ShowRateBar(b && action=="live");
#endif
        Btn("Check").Content=(b && action=="live")?"结束实战":"检查环境";
        Btn("Check").IsEnabled=!b || action=="live";
        var bar=Get<ProgressBar>("Wait");
        bar.IsIndeterminate=b;
        bar.Visibility=b?Visibility.Visible:Visibility.Hidden;
        Mouse.OverrideCursor=null;
    }
    static async void Start(string mode) {
        if(busy)return;
        action=mode;stopping=false;openAfter="";last="";inSession=false;
        signalPath=Path.Combine(Records,"stop-"+Guid.NewGuid().ToString("N")+".flag");
        SetBusy(true);
        try {
            int code=await Task.Run(()=>Execute(mode));
            SetBusy(false);
            if(stopping || code==2 && last=="") Status("本次演示已停止。");
            else if(code==0) {
                Status(last);
                if(openAfter!="" && !closeAfter) Reveal(openAfter);
            } else Status(last==""?"演示未完成，详情见运行记录。":last,true);
        } catch(Exception e) { SetBusy(false);Status("启动失败。"+e.Message,true); }
        if(closeAfter) ui.Close();
    }
    static void Stop() {
        if(stopping || !busy) return;
        if(action!="live") { Status("正在完成本次计算，请稍候…");return; }
        try {
            Directory.CreateDirectory(Records); File.WriteAllText(signalPath,"stop");
            stopping=true;Btn("Check").IsEnabled=false;
            Status("正在关闭本次实战窗口并保存记录…");
        } catch(Exception e) {Status(e.Message,true);}
    }
    static bool ConfirmSettings() {
#if SEED_PICK
        if(!CommitSeed()) return false;
        asc=Pick("Asc").SelectedIndex; speed=Pick("Speed").SelectedIndex+1;
        Txt("Settings").Text="A"+asc+"   ·   "+speed+" 倍速   ·   "+SeedCaption();
#else
        asc=Pick("Asc").SelectedIndex; speed=Pick("Speed").SelectedIndex+1; seed=Pick("Seed").SelectedIndex;
        Txt("Settings").Text="A"+asc+"     ·     "+speed+" 倍速     ·     "+seedTexts[seed];
#endif
        Get<Border>("Panel").Visibility=Visibility.Collapsed;
        return true;
    }
    static void SetChoices(int a,int sp,int sd) {
        Pick("Asc").SelectedIndex=a;Pick("Speed").SelectedIndex=sp-1;
#if SEED_PICK
        SetSeedEditor(sd);
#else
        Pick("Seed").SelectedIndex=sd;
#endif
    }
    static void PaintNodes() {
        var nodes=Get<Canvas>("Nodes");
        int[] pts={604,357,647,303,699,263,747,247,731,219,758,194,747,165,660,241,683,204,728,181,596,277,623,240,805,277,767,314,695,345};
        for(int i=0;i<pts.Length;i+=2) {
            bool active=i<14;
            double r=active?5.5:4;
            var dot=new Ellipse{Width=2*r,Height=2*r,Stroke=Ink(active?"#FFDA98":"#90ADBD"),StrokeThickness=active?2:1.4,Fill=Ink(i==4?"#FFDC97":"#163550")};
            Canvas.SetLeft(dot,pts[i]-r);Canvas.SetTop(dot,pts[i+1]-r);nodes.Children.Add(dot);
        }
    }
    static void Wire() {
#if SEED_PICK
        WireSeeds();
#endif
#if MODEL_PICK
        WireModels();
#endif
        for(int i=0;i<=20;i++) Pick("Asc").Items.Add("A"+i);
#if SPEED20
        WireSpeed();
#else
        for(int i=1;i<=4;i++) Pick("Speed").Items.Add(i+" 倍速");
#endif
        SetChoices(asc,speed,seed);ConfirmSettings();PaintNodes();
        Btn("Live").Click+=(s,e)=>{if(Get<Border>("Panel").Visibility==Visibility.Visible && !ConfirmSettings())return;Start("live");};
        Btn("Compare").Click+=(s,e)=>{if(Get<Border>("Panel").Visibility==Visibility.Visible && !ConfirmSettings())return;Start("compare");};
        Btn("Check").Click+=(s,e)=>{if(busy)Stop();else Start("check");};
        Btn("Slides").Click+=(s,e)=>{string f=Deck();if(f!=null)Reveal(f);else Reveal(Slides);};
        Btn("Slides").MouseRightButtonUp+=(s,e)=>Reveal(Slides);
        Btn("Slides").MouseEnter+=(s,e)=>{var f=Deck();Btn("Slides").ToolTip=f==null?"打开课件文件夹":Path.GetFileName(f)+"　·　右键打开课件目录";};
        Btn("Replay").Click+=(s,e)=>Reveal(Path.Combine(Assets,"实战复盘.html"));
        Btn("Files").Click+=(s,e)=>Reveal(Assets);
        Btn("Records").Click+=(s,e)=>{try{Directory.CreateDirectory(Records);Reveal(Records);}catch(Exception x){Status(x.Message,true);}};
        Btn("Options").Click+=(s,e)=>{
            var panel=Get<Border>("Panel");
            if(panel.IsVisible)ConfirmSettings();
            else {SetChoices(asc,speed,seed);panel.Visibility=Visibility.Visible;}
        };
        Btn("Apply").Click+=(s,e)=>ConfirmSettings();
#if SEED_PICK
        Btn("Defaults").Click+=(s,e)=>SetChoices(10,3,Quick);
#else
        Btn("Defaults").Click+=(s,e)=>SetChoices(10,3,0);
#endif
        ui.PreviewKeyDown+=(s,e)=>{if(e.Key==Key.Escape)Get<Border>("Panel").Visibility=Visibility.Collapsed;};
        ui.Closing+=(s,e)=>{if(busy){e.Cancel=true;closeAfter=true;Stop();}};
        var screen=SystemParameters.WorkArea;
        double factor=Math.Min(1,Math.Min((screen.Width-12)/984,(screen.Height-12)/632));
        ui.Width=968*factor+16;ui.Height=592*factor+40;
    }
    static void Preview(string filename,bool panel) {
        if(panel)Get<Border>("Panel").Visibility=Visibility.Visible;
        var v=(FrameworkElement)ui.Content;
        v.Measure(new Size(968,592));v.Arrange(new Rect(0,0,968,592));v.UpdateLayout();
        var bitmap=new RenderTargetBitmap(968,592,96,96,PixelFormats.Pbgra32);bitmap.Render(v);
        var enc=new PngBitmapEncoder();enc.Frames.Add(BitmapFrame.Create(bitmap));
        using(var f=File.Create(filename))enc.Save(f);
    }
    [STAThread]
    public static int Main(string[] args) {
        bool fresh;
#if MODEL_PICK
        modelKey=ReadModel();
        if(args.Contains("--model")) {
            if(args.Length<2 || Array.IndexOf(args,"--model")!=args.Length-2)return 13;
            modelKey=args[args.Length-1];
            if(modelKey!="S" && modelKey!="T")return 13;
            args=args.Take(args.Length-2).ToArray();
        }
#endif
        string arg=args.Length==0?"":args[0];
        batch=arg=="--test";
        using(var gate=new Mutex(true,@"Local\SpireNetClassroom-2026",out fresh)) {
            if(!fresh && arg!="--preview"){
                if(!batch)MessageBox.Show("演示中心已在运行，请切回已打开的窗口。","SpireNet");
                return 12;
            }
            try {
                if(batch){
                    if(args.Length<2 || !new[]{"check","compare","protocol","live"}.Contains(args[1]))return 13;
                    seed=args.Length>2?int.Parse(args[2]):2;
                    signalPath=Path.Combine(Records,"test-stop-"+Guid.NewGuid().ToString("N")+".flag");
                    return Execute(args[1]);
                }
                var app=new Application();
                using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("Launcher.xaml"))
                    ui=(Window)XamlReader.Load(stream);
#if STABLE_VIEW
                ui.Title+="  v1.3.1";
#elif SEED_PICK
                ui.Title+="  v1.3.0";
#elif ENERGY_FIX
                ui.Title+="  v1.2.1";
#elif MODEL_PICK
                ui.Title+="  v1.2.0";
#elif SETTLEMENT
                ui.Title+="  v1.1.1";
#elif SPEED20
                ui.Title+="  v1.1.0";
#elif STEAM_LOOKUP
                ui.Title+="  v1.0.1";
#endif
                Wire();
#if SEED_PICK
                if(arg=="--live" && args.Length==3){
                    ulong code;
                    if(!ParseNumber(args[1],out code) && (!args[1].Any(Char.IsLetter) || !ParseCode(args[1],out code)))return 13;
                    seed=Custom;seeds[Custom]=code.ToString(CultureInfo.InvariantCulture);
                    int rate;
                    if(!int.TryParse(args[2],out rate))return 13;
                }
                if(arg=="--live" && args.Length>3)return 13;
#elif SETTLEMENT
                if(arg=="--live" && args.Length==3){
                    long code;
                    if(!long.TryParse(args[1],out code) || code<1 || code>=(1L<<48))return 13;
                    seed=1;seeds[1]=code.ToString(CultureInfo.InvariantCulture);seedTexts[1]="指定种子";
                }
#endif
#if SPEED20
                if((arg=="--live" || arg=="--preview") && args.Length>1) {
                    int requested;
                    if(int.TryParse(args[args.Length-1],out requested)) {
                        if(requested<1 || requested>MaxSpeed)return 13;
                        SetChoices(asc,requested,seed);ConfirmSettings();
                    }
                }
                if(arg=="--preview" && args.Length>2 && args[2]=="live") {
                    action="live";SetBusy(true);Get<StackPanel>("RateBar").IsEnabled=true;
                    Preview(args[1],false);return 0;
                }
#endif
#if SEED_PICK
                if(arg=="--preview" && args.Length>2 && args[2]=="custom"){
                    Pick("Seed").SelectedValue=Custom;
                    Get<TextBox>("SeedCode").Text="3I5MLEF4R0";
                }
                if(arg=="--preview" && args.Length>2 && args[2]=="opening"){
                    action="live";SetBusy(true);Get<StackPanel>("RateBar").IsEnabled=true;
                    OpeningStatus(true);Preview(args[1],false);return 0;
                }
#endif
                if(arg=="--preview"){Preview(args[1],args.Length>2);return 0;}
                if(Path.GetFileNameWithoutExtension(Assembly.GetExecutingAssembly().Location)=="一键实战" || arg=="--live")
                    ui.ContentRendered+=(s,e)=>{if(action=="")Start("live");};
                app.Run(ui);
                return 0;
            } catch(Exception x) {
                try{Directory.CreateDirectory(Records);File.WriteAllText(Path.Combine(Records,"launcher-error.log"),x.ToString(),Utf8);}catch{}
                if(!batch && arg!="--preview")MessageBox.Show(x.GetBaseException().Message,"SpireNet 启动失败");
                return 1;
            } finally { if(fresh)gate.ReleaseMutex(); }
        }
    }
}
