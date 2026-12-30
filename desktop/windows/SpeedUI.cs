using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;

partial class Classroom {
    const int MaxSpeed=20;
    static DispatcherTimer rateTimer;
    static bool syncingRate;
    static string rateDirectory;
    static int requestedRate;
    static DateTime requestTime;

    // Bind the new control code to this executable. Reuse the original model and runtime ZIPs.
    static ZipArchive OpenSpeedUpdate(){
        var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("Speed.zip");
        if(stream==null)throw new InvalidDataException("缺少倍速更新组件。");
        using(var sha=SHA256.Create()) {
            if(!String.Equals(BitConverter.ToString(sha.ComputeHash(stream)).Replace("-",""),SpeedInfo.Digest,StringComparison.OrdinalIgnoreCase)){
                stream.Dispose();throw new InvalidDataException("倍速组件校验失败，请重新解压更新。");
            }
        }
        stream.Position=0;
        return new ZipArchive(stream,ZipArchiveMode.Read,false);
    }
    static void DisplayRate(int value) {
        if(value<1 || value>MaxSpeed)return;
        syncingRate=true;
        try{
            Pick("LiveRate").SelectedIndex=value-1;
            Btn("RateMinus").IsEnabled=value>1;
            Btn("RatePlus").IsEnabled=Btn("RateMax").IsEnabled=value<MaxSpeed;
        }finally{syncingRate=false;}
    }
    static void ShowRateBar(bool live){
        rateTimer.Stop();
        rateDirectory=null;
        requestedRate=0;
        Btn("Options").Visibility=live?Visibility.Collapsed:Visibility.Visible;
        var bar=Get<StackPanel>("RateBar");
        bar.Visibility=live?Visibility.Visible:Visibility.Collapsed;
        bar.IsEnabled=false;
        if(live)DisplayRate(speed);
    }
    static void ConnectSpeed(string name){
        if(!Regex.IsMatch(name,@"^online-[0-9]{1,24}\.logs$"))return;
        RunUI(delegate {
            if(!busy || stopping || action!="live")return;
            rateDirectory=Path.Combine(Records,name);
            Get<StackPanel>("RateBar").IsEnabled=true;
            rateTimer.Start();
        });
    }
    static void RequestRate(int value){
        if(syncingRate || rateDirectory==null || stopping || value<1 || value>MaxSpeed)return;
        var temp=Path.Combine(rateDirectory,"rate.tmp");
        var file=Path.Combine(rateDirectory,"rate.request");
        try {
            File.WriteAllText(temp,value.ToString(System.Globalization.CultureInfo.InvariantCulture),Encoding.ASCII);
            // The game can consume the previous request between the existence check and the rename.
            if(File.Exists(file)){
                try {File.Replace(temp,file,null);}
                catch(FileNotFoundException){File.Move(temp,file);}
            } else File.Move(temp,file);
            requestedRate=value;
            requestTime=DateTime.UtcNow;
            DisplayRate(value);
        }catch(Exception e){
            requestedRate=0;
            Status("未能调速，请在游戏窗口按加减键。"+e.Message,true);
        }
    }
    static void SyncRate(){
        if(rateDirectory==null || stopping || Pick("LiveRate").IsDropDownOpen)return;
        try{
            // Share deletion so the mod can publish the next complete snapshot by atomic rename.
            string file=Path.Combine(rateDirectory,"playback.state");
            if(!File.Exists(file))return;
            using(var f=new FileStream(file,FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete))
            using(var r=new StreamReader(f,Encoding.ASCII)){
                int value;
                if(f.Length>160 || !int.TryParse(r.ReadToEnd().Split(' ')[0],out value))return;
                if(requestedRate!=0 && value!=requestedRate && (DateTime.UtcNow-requestTime).TotalMilliseconds<600)return;
                requestedRate=0;
                if(value!=Pick("LiveRate").SelectedIndex+1)DisplayRate(value);
            }
        }catch(IOException){}catch(UnauthorizedAccessException){}
    }
    static void WireSpeed(){
        Txt("SpeedLabel").Text="实战初速  ·  1–20 倍";
        Txt("RateKey").Text="− / +";
        Txt("RateKeyHelp").Text="逐档调速";
        Get<StackPanel>("MaxKey").Visibility=Visibility.Visible;
        for(int i=1;i<=MaxSpeed;i++){
            Pick("Speed").Items.Add(i+" 倍速"); Pick("LiveRate").Items.Add(i+" 倍速");
        }
        rateTimer=new DispatcherTimer{Interval=TimeSpan.FromMilliseconds(150)};
        rateTimer.Tick+=(s,e)=>SyncRate();
        Btn("RateMinus").Click+=(s,e)=>RequestRate(Pick("LiveRate").SelectedIndex);
        Btn("RatePlus").Click+=(s,e)=>RequestRate(Pick("LiveRate").SelectedIndex+2);
        Btn("RateMax").Click+=(s,e)=>RequestRate(MaxSpeed);
        Pick("LiveRate").SelectionChanged+=(s,e)=>RequestRate(Pick("LiveRate").SelectedIndex+1);
    }
}
