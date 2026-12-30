using Microsoft.Win32;
using System;
using System.IO;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Reflection;
using System.Security.Cryptography;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

// ModTheSpire 3.30.3 looks for a Steam library list relative to ProgramFiles.
// Scope a one-library list to the child processes. The original Steam client, app
// manifest, game, JRE, and Workshop are always read from the actual installation.
internal sealed class SteamLookup : IDisposable {
    readonly string root;
    string folder, index, probe;
    public string Message {get;private set;}
    public SteamLookup(string home) {
        root=Path.Combine(home,"lookup-"+Guid.NewGuid().ToString("N"));
    }

    [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)]
    static extern uint GetShortPathName(string src,StringBuilder dst,uint count);

    internal static List<string> Libraries(string steam) {
        var list=new List<string>();
        if(String.IsNullOrWhiteSpace(steam))return list;
        list.Add(Path.GetFullPath(steam));
        var vdf=Path.Combine(steam,"steamapps","libraryfolders.vdf");
        if(File.Exists(vdf)){
            foreach(Match m in Regex.Matches(File.ReadAllText(vdf, Encoding.UTF8),@"""path""\s+""([^""]+)""",RegexOptions.IgnoreCase)){
                string item=m.Groups[1].Value.Replace(@"\\",@"\");
                if(!Path.IsPathRooted(item))continue;
                string lib=Path.GetFullPath(item);
                if(!list.Contains(lib,StringComparer.OrdinalIgnoreCase))list.Add(lib);
            }
        }
        return list;
    }

    static bool IsPinned(string file,string hash) {
        if(!File.Exists(file))return false;
        using(var s=File.OpenRead(file))
        using(var h=SHA256.Create())
            return String.Equals(BitConverter.ToString(h.ComputeHash(s)).Replace("-",""),hash,StringComparison.OrdinalIgnoreCase);
    }
    static bool Representable(string s, Encoding enc) {
        return enc.GetString(enc.GetBytes(s))==s;
    }
    internal static string PortableRoot(string s) {
        var enc=Encoding.Default;
        if(Representable(s,enc))return s;
        var b=new StringBuilder(32768);
        var n=GetShortPathName(s,b,(uint)b.Capacity);
        if(n>0 && n<b.Capacity && Directory.Exists(b.ToString()) && Representable(b.ToString(),enc))return b.ToString();
        return null;
    }
    internal void Configure(ProcessStartInfo psi) {
        // On 64-bit Windows ProgramFiles can be regenerated from ProgramW6432.
        psi.EnvironmentVariables["ProgramFiles"]=root;
        psi.EnvironmentVariables["ProgramW6432"]=root;
    }
    int Fail(int code,string message,TextWriter log) {
        Message=message;
        log.WriteLine("@error "+message);
        log.WriteLine("ExitCode="+code);
        return code;
    }
    internal int Prepare(ProcessStartInfo run,TextWriter log) {
#if STABLE_VIEW
        log.WriteLine("SpireNet Windows 1.3.1 / ModTheSpire path check");
#elif SEED_PICK
        log.WriteLine("SpireNet Windows 1.3.0 / ModTheSpire path check");
#elif ENERGY_FIX
        log.WriteLine("SpireNet Windows 1.2.1 / ModTheSpire path check");
#elif MODEL_PICK
        log.WriteLine("SpireNet Windows 1.2.0 / ModTheSpire path check");
#elif SETTLEMENT
        log.WriteLine("SpireNet Windows 1.1.1 / ModTheSpire path check");
#elif SPEED20
        log.WriteLine("SpireNet Windows 1.1.0 / ModTheSpire path check");
#else
        log.WriteLine("SpireNet Windows 1.0.1 / ModTheSpire path check");
#endif
        string steam=Registry.GetValue(@"HKEY_CURRENT_USER\Software\Valve\Steam","SteamPath",null) as string;
        var libraries=Libraries(steam);
        if(libraries.Count==0 || !File.Exists(Path.Combine(steam,"steam.exe")))
            return Fail(31,"未找到本机 Steam。请先安装、登录并运行 Steam。",log);
        var lib=libraries.FirstOrDefault(p=>File.Exists(Path.Combine(p,@"steamapps\common\SlayTheSpire\desktop-1.0.jar")));
        if(lib==null)return Fail(32,"Steam 游戏库缺少 desktop-1.0.jar。请在 Steam 验证一代游戏文件完整性。",log);
        if(!File.Exists(Path.Combine(lib,@"steamapps\appmanifest_646570.acf")))
            return Fail(33,"Steam 未识别这份游戏安装。请在库中启动一次一代，退出后重试。",log);
        var game=Path.Combine(lib,@"steamapps\common\SlayTheSpire");
        var workshop=libraries.Select(p=>Path.Combine(p,@"steamapps\workshop\content\646570")).FirstOrDefault(
            p=>File.Exists(Path.Combine(p,@"1605060445\ModTheSpire.jar")) && File.Exists(Path.Combine(p,@"1605833019\BaseMod.jar")));
        if(workshop==null)return Fail(34,"请在同一 Steam 工坊库下载 ModTheSpire 和 BaseMod。",log);
        string java=Path.Combine(game,@"jre\bin\java.exe");
        string mts=Path.Combine(workshop,@"1605060445\ModTheSpire.jar");
        if(!IsPinned(java,SteamHashes.Java) || !IsPinned(Path.Combine(game,@"jre\lib\rt.jar"),SteamHashes.Rt))
            return Fail(35,"游戏自带的 Java 不匹配，请在 Steam 中验证一代游戏文件完整性。",log);
        if(!IsPinned(mts,SteamHashes.MTS))
            return Fail(36,"请检查创意工坊中的 ModTheSpire 3.30.3 文件。",log);
        string target=PortableRoot(lib);
        if(target==null)return Fail(37,"当前系统编码无法表示游戏库路径。请用 Steam 将游戏移至英文路径的库。",log);
        folder=Path.Combine(root,"Steam","steamapps");
        Directory.CreateDirectory(folder);
        index=Path.Combine(folder,"libraryfolders.vdf");
        File.WriteAllText(index,"\"libraryfolders\"\n{\n\t\"0\"\n\t{\n\t\t\"path\"\t\t\""+target.Replace('\\','/')+"\"\n\t}\n}\n",Encoding.Default);
        probe=Path.Combine(root,"CheckLibrary.class");
        using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("CheckLibrary.class"))
        using(var f=new FileStream(probe,FileMode.CreateNew,FileAccess.Write))stream.CopyTo(f);

        // Verify the mod loader itself sees the same two files; do not start a game.
        var test=new ProcessStartInfo(java,"-cp \".;"+mts+"\" CheckLibrary \""+game+"\""){
            UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=root,
            RedirectStandardOutput=true,RedirectStandardError=true};
        foreach(string key in new[]{"_JAVA_OPTIONS","JAVA_TOOL_OPTIONS","JDK_JAVA_OPTIONS","CLASSPATH"})test.EnvironmentVariables.Remove(key);
        test.EnvironmentVariables["LOCALAPPDATA"]=root;
        test.EnvironmentVariables["APPDATA"]=root;
        test.EnvironmentVariables["PATH"]=run.EnvironmentVariables["PATH"];
        Configure(test);
        int rc;
        using(var child=new Process{StartInfo=test}){
            child.OutputDataReceived+=(s,e)=>{if(e.Data!=null)log.WriteLine("[MTS] "+e.Data);};
            child.ErrorDataReceived+=(s,e)=>{if(e.Data!=null)log.WriteLine("[MTS] "+e.Data);};
            child.Start();child.BeginOutputReadLine();child.BeginErrorReadLine();
            if(!child.WaitForExit(20000)){
                if(!child.HasExited)child.Kill();
                child.WaitForExit();
                return Fail(38,"模组路径检测超时，请检查 Steam 游戏安装与运行记录。",log);
            }
            child.WaitForExit();rc=child.ExitCode;
        }
        log.WriteLine("SteamSearch rc="+rc+"  library="+libraries.IndexOf(lib));
        if(rc!=0)return Fail(39,"ModTheSpire 无法定位游戏或 Java，请验证 Steam 游戏文件并查看运行记录。",log);
        Configure(run);
        return 0;
    }
    public void Dispose() {
        // Only remove these private files and empty directories. Never recurse into a Steam library.
        foreach(string f in new[]{probe,index}){
            if(f==null)continue;
            try{File.Delete(f);}catch(IOException){}catch(UnauthorizedAccessException){}
        }
        if(folder==null)return;
        foreach(string d in new[]{folder,Path.Combine(root,"Steam"),root}){
            try{Directory.Delete(d,false);}catch(IOException){}catch(UnauthorizedAccessException){}
        }
    }
}
