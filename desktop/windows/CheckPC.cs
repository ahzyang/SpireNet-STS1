using Microsoft.Win32;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;

// Check the same library, game and Workshop pairs as entry.py. Never read Steam user data.
public class CheckPC {
    static readonly string BaseDir=AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Records=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"SpireNetClassroom","records");
    static readonly string Center=Path.Combine(BaseDir,"演示中心.exe"), Live=Path.Combine(BaseDir,"一键实战.exe");
    const string RegKey=@"HKEY_CURRENT_USER\Software\Valve\Steam";
    const string Help="https://help.steampowered.com/zh-cn/faqs/view/";
    const string WS="https://steamcommunity.com/sharedfiles/filedetails/?id=";
    const string MTS=@"1605060445\ModTheSpire.jar", BM=@"1605833019\BaseMod.jar";
    const string GameFile="desktop-1.0.jar";
    static readonly string[] Labels={"Steam 客户端","杀戮尖塔 Ⅰ","ModTheSpire","BaseMod","SpireNet"};
    static readonly string[] Links={"https://store.steampowered.com/about/","https://store.steampowered.com/app/646570/Slay_the_Spire/",WS+"1605060445",WS+"1605833019",Records};
    static readonly string[] Captions={"安装 Steam ↗","游戏页面 ↗","创意工坊 ↗","创意工坊 ↗","运行记录"};
    public class Item {
        public bool OK;
        public string Name,Info;
        public Item(bool ok,string name,string info){OK=ok;Name=name;Info=info;}
    }
    static Item Yes(string title,string info){return new Item(true,title,info);}
    static Item No(string title,string info){return new Item(false,title,info);}
    static bool Matches(string file,string expected) {
        try {
            using(var input=File.OpenRead(file))
            using(var sha=SHA256.Create())
                return BitConverter.ToString(sha.ComputeHash(input)).Replace("-","").Equals(expected,StringComparison.OrdinalIgnoreCase);
        } catch (IOException) {return false;} catch (UnauthorizedAccessException) {return false;}
    }
    static bool SteamRunning() {
        try {
            int pid=Convert.ToInt32(Registry.GetValue(RegKey+@"\ActiveProcess","pid",0));
            if(pid<=0)return false;
            using(var p=Process.GetProcessById(pid))return p.ProcessName.Equals("steam",StringComparison.OrdinalIgnoreCase) && !p.HasExited;
        } catch {return false;}
    }
    static Item Mod(string folder,string file,string sha,string version,Func<string,bool> exists) {
        if(folder==null || !exists(Path.Combine(folder,file)))return No("未找到","请在工坊订阅，等 Steam 下载完成再检查。");
        if(!Matches(Path.Combine(folder,file),sha))return No("校验失败","需要 "+version+"，请核对工坊版本和下载状态。");
        return Yes("版本匹配",version+"   ·   已从本机创意工坊找到");
    }
    public static Item[] Inspect(string root,bool running,bool busy,Func<string,bool> exists) {
        var a=new Item[5];
        var libs=new List<string>();
        if(String.IsNullOrEmpty(root) || !exists(Path.Combine(root,"steam.exe"))) {
            a[0]=No("未找到","请先安装 Steam，在线登录有游戏使用权的账号。");
        } else {
            a[0]=running?Yes("正在运行","仅检测进程，账号授权须由 Steam 确认。"):No("未运行","请打开 Steam，确认已成功登录。");
            var steamapps=Path.Combine(root,"steamapps");
            libs.Add(steamapps);
            var vdf=Path.Combine(steamapps,"libraryfolders.vdf");
            if(exists(vdf)) {
                foreach(Match m in Regex.Matches(File.ReadAllText(vdf),@"""path""\s+""([^""]+)""",RegexOptions.IgnoreCase)) {
                    string lib=Path.Combine(m.Groups[1].Value.Replace(@"\\",@"\"),"steamapps");
                    if(!libs.Contains(lib,StringComparer.OrdinalIgnoreCase))libs.Add(lib);
                }
            }
        }
        var game=libs.Select(l=>Path.Combine(l,@"common\SlayTheSpire")).FirstOrDefault(d=>exists(Path.Combine(d,GameFile)));
        if(game==null)a[1]=No("未找到","在 Steam 库安装一代，或用 Steam 恢复备份。");
        else if(!Matches(Path.Combine(game,GameFile),Pinned.Game))a[1]=No("校验失败","实战需要 V2.3.4，请在 Steam 核对游戏版本。");
        else if(!Matches(Path.Combine(game,@"jre\bin\java.exe"),Pinned.Java) || !Matches(Path.Combine(game,@"jre\lib\rt.jar"),Pinned.Rt))
            a[1]=No("Java 异常","请通过 Steam 验证游戏文件的完整性。");
        else if(busy)a[1]=No("游戏运行中","先退出当前游戏，再重新检查。");
        else a[1]=Yes("版本匹配","V2.3.4   ·   含游戏自带的 Java 运行环境");
        var roots=libs.Select(l=>Path.Combine(l,@"workshop\content\646570")).ToList();
        var both=roots.FirstOrDefault(d=>exists(Path.Combine(d,MTS)) && exists(Path.Combine(d,BM)));
        a[2]=Mod(both??roots.FirstOrDefault(d=>exists(Path.Combine(d,MTS))),MTS,Pinned.MTS,"3.30.3",exists);
        a[3]=Mod(both??roots.FirstOrDefault(d=>exists(Path.Combine(d,BM))),BM,Pinned.BM,"5.56.0",exists);
        if(both==null && a[2].OK && a[3].OK)a[3]=No("分属不同库","两个模组需要由 Steam 安装在同一工坊库。");
        if(!Matches(Center,Pinned.Center) || !Matches(Live,Pinned.Live) ||
           !exists(Path.Combine(BaseDir,@"程序\runtime.zip")) || !exists(Path.Combine(BaseDir,@"程序\SpireNet.zip")))
            a[4]=No("包不完整","请将课堂演示 ZIP 整体解压到同一个目录。");
        else a[4]=No("待检查","请先完成上方项目，再检查模型与通信模组。");
        return a;
    }
    static Item VerifyRuntime() {
        // The existing batch command verifies hashes, loads both models' dependencies,
        // verifies Workshop files and prepares the private mod. It does not start a game.
        var options=new ProcessStartInfo(Center,"--test check"){WorkingDirectory=BaseDir,UseShellExecute=false,CreateNoWindow=true};
        using(var child=Process.Start(options)) {
            child.WaitForExit();
            if(child.ExitCode==12)return No("正在使用","请先关闭演示中心和一键实战，再重新检查。");
#if STEAM_LOOKUP
            if(child.ExitCode==32)return No("缺少主文件","请在 Steam 验证一代的游戏文件完整性。");
            if(child.ExitCode==33)return No("安装未识别","请在 Steam 启动一次一代，退出后重新检查。");
            if(child.ExitCode==37)return No("路径编码异常","请用 Steam 将游戏移至英文路径的库。");
            if(child.ExitCode==38)return No("检查超时","请检查 Steam 是否正常运行，再重新检查。");
            if(child.ExitCode==39)return No("路径异常","ModTheSpire 未找到游戏或 Java，请查看 check 日志。");
#endif
            if(child.ExitCode!=0)return No("检查失败","查看运行记录中最新的 check 日志，再重新检查。");
        }
#if STEAM_LOOKUP
        return Yes("检查通过","模型、通信模组与 ModTheSpire 游戏路径正常。");
#else
        return Yes("检查通过","模型文件、CPU 环境与通信模组已通过检查。");
#endif
    }
    static Item[] Scan() {
        var a=Inspect(Registry.GetValue(RegKey,"SteamPath",null) as string,SteamRunning(),
                      Convert.ToInt32(Registry.GetValue(RegKey+@"\Apps\646570","Running",0))!=0,File.Exists);
        if(a.Take(4).All(x=>x.OK) && a[4].Name=="待检查")a[4]=VerifyRuntime();
        return a;
    }

    static Window window;
    static TextBlock[] statuses=new TextBlock[5], details=new TextBlock[5];
    static Button B(string name){return (Button)window.FindName(name);}
    static TextBlock T(string name){return (TextBlock)window.FindName(name);}
    static Brush Ink(string code){return (Brush)new BrushConverter().ConvertFromString(code);}
    static void Open(string value) {
        try {
            if(value==Records && !Directory.Exists(Records)){MessageBox.Show(window,"本机还没有运行记录。","SpireNet");return;}
            if(value==Live && !Matches(Live,Pinned.Live))throw new InvalidDataException("请重新解压演示包。");
            Process.Start(new ProcessStartInfo(value){UseShellExecute=true,WorkingDirectory=BaseDir});
            if(value==Live)window.Close();
        } catch(Exception e) { MessageBox.Show(window,"无法打开。"+e.Message,"SpireNet"); }
    }
    static TextBlock Cell(Grid grid,int col,string text,double size,string color) {
        var t=new TextBlock{Text=text,FontSize=size,Foreground=Ink(color),VerticalAlignment=VerticalAlignment.Center,TextTrimming=TextTrimming.CharacterEllipsis};
        Grid.SetColumn(t,col);grid.Children.Add(t);return t;
    }
    static void Wire() {
#if STABLE_VIEW
        window.Title+="  v1.3.1";
#elif SEED_PICK
        window.Title+="  v1.3.0";
#elif ENERGY_FIX
        window.Title+="  v1.2.1";
#elif MODEL_PICK
        window.Title+="  v1.2.0";
#elif SETTLEMENT
        window.Title+="  v1.1.1";
#elif SPEED20
        window.Title+="  v1.1.0";
#elif STEAM_LOOKUP
        window.Title+="  v1.0.1";
#endif
        var list=(StackPanel)window.FindName("Rows");
        for(int i=0;i<Labels.Length;i++) {
            var row=new Grid{Height=57};
            foreach(int w in new[]{156,130,394,120})row.ColumnDefinitions.Add(new ColumnDefinition{Width=new GridLength(w)});
            Cell(row,0,Labels[i],16,"#F3F7FE").FontWeight=FontWeights.SemiBold;
            statuses[i]=Cell(row,1,"",14,"#8AB9D5");
            details[i]=Cell(row,2,"",14,"#B6CDE1");
            string link=Links[i];
            var btn=new Button{Content=Captions[i],ToolTip=link,VerticalAlignment=VerticalAlignment.Center};
            btn.Click+=(s,e)=>Open(link); Grid.SetColumn(btn,3);row.Children.Add(btn);
            list.Children.Add(new Border{BorderBrush=Ink("#263A53"),BorderThickness=new Thickness(0,0,0,1),Child=row});
        }
        B("Backup").Click+=(s,e)=>Open(Help+"4593-5cb7-dc3c-64f0");
        B("Offline").Click+=(s,e)=>Open(Help+"0e18-319b-e34b-b2c8");
        B("Refresh").Click+=(s,e)=>Refresh();
        B("Live").Click+=(s,e)=>Open(Live);
        var screen=SystemParameters.WorkArea;
        double k=Math.Min(1,Math.Min((screen.Width-12)/880,(screen.Height-12)/640));
        window.Width=864*k+16;window.Height=600*k+40;
    }
    static bool Show(Item[] a) {
        int ok=a.Count(x=>x.OK);
        bool ready=ok==a.Length;
        int first=Array.FindIndex(a,x=>!x.OK);
        T("Summary").Text=ready?"本机检查通过   ·   还需断网彩排":"请先处理 "+Labels[first]+"    ·    "+ok+" / 5 项通过";
        T("Summary").Foreground=Ink(ready?"#8AE5C1":"#FFD18E");
        T("Tip").Text=ready?"请在目标电脑确认 Steam 离线可用。彩排成功后，现场双击「一键实战.exe」。":a[first].Info;
        for(int i=0;i<a.Length;i++) {
            statuses[i].Text=(a[i].OK?"✓   ":"•   ")+a[i].Name;
            statuses[i].Foreground=Ink(a[i].OK?"#86E1BB":"#FFD18E");
            details[i].Text=a[i].Info;details[i].ToolTip=a[i].Info;
        }
        B("Live").IsEnabled=ready;
        return ready;
    }
    static async void Refresh() {
        B("Refresh").IsEnabled=false;B("Live").IsEnabled=false;
        T("Summary").Text="正在检查这台电脑…"; T("Summary").Foreground=Ink("#F3F7FE");
        T("Tip").Text="首次检查会展开演示环境，请预留 1 GB 空间。";
        for(int i=0;i<5;i++){statuses[i].Text="检查中…";statuses[i].Foreground=Ink("#8AB9D5");details[i].Text="";details[i].ToolTip=null;}
        try { Show(await Task.Run(()=>Scan())); }
        catch(Exception ex) {
            T("Summary").Text="检查未完成，请检查 Steam 库与演示目录的访问权限。";
            T("Tip").Text=ex.Message;T("Tip").ToolTip=ex.Message;
            foreach(var t in statuses)t.Text="未完成";
        } finally {B("Refresh").IsEnabled=true;}
    }
    public static void Preview(string path,Item[] a) {
        Show(a);
        var visual=(FrameworkElement)window.Content;
        visual.Measure(new Size(864,600));visual.Arrange(new Rect(0,0,864,600));visual.UpdateLayout();
        var bmp=new RenderTargetBitmap(864,600,96,96,PixelFormats.Pbgra32);bmp.Render(visual);
        var png=new PngBitmapEncoder();png.Frames.Add(BitmapFrame.Create(bmp));
        using(var f=File.Create(path))png.Save(f);
    }
    public static void Setup() {
        using(var stream=typeof(CheckPC).Assembly.GetManifestResourceStream("CheckPC.xaml"))window=(Window)XamlReader.Load(stream);
        Wire();
    }
    [STAThread]
    public static int Main(string[] args) {
        bool test=args.Length==2 && args[0]=="--preview";
        try {
            var app=new Application();
            Setup();
            if(test){var a=Scan();Preview(args[1],a);return a.All(x=>x.OK)?0:2;}
            window.ContentRendered+=(s,e)=>Refresh();app.Run(window);
            return 0;
        } catch(Exception e){
            if(!test)MessageBox.Show(e.GetBaseException().Message,"SpireNet");
            else File.WriteAllText(args[1]+".error.txt",e.ToString());
            return 1;
        }
    }
}
