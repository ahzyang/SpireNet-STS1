using System;
using System.Reflection;
using System.IO;
using System.Windows;
using System.Windows.Markup;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
class RateUiTest {
    static Type t;
    static Window ui;
    static BindingFlags flags=BindingFlags.NonPublic|BindingFlags.Static;
    static object Call(string name,params object[] a){return t.GetMethod(name,flags).Invoke(null,a);}
    static FieldInfo Field(string name){return t.GetField(name,flags);}
    static void Check(bool val,[System.Runtime.CompilerServices.CallerLineNumber] int line=0){if(!val)throw new InvalidOperationException("WPF check failed at "+line);}
    static void Hit(string name){ ((Button)ui.FindName(name)).RaiseEvent(new RoutedEventArgs(Button.ClickEvent));}
    static bool PressF5(){
        var handle=new WindowInteropHelper(ui).EnsureHandle();
        var k=new KeyEventArgs(Keyboard.PrimaryDevice,HwndSource.FromHwnd(handle),Environment.TickCount,Key.F5);
        k.RoutedEvent=Keyboard.PreviewKeyDownEvent;
        ui.RaiseEvent(k);
        return k.Handled;
    }
    [STAThread] static int Main(string[] args){
        try{Tests(args);return 0;}
        catch(Exception e){
            for(var x=e;x!=null;x=x.InnerException)Console.WriteLine(x.GetType().FullName+" "+x.Message);
            return 1;
        }
    }
    static void Tests(string[] args){
        var app=new Application();
        var asm=Assembly.LoadFrom(args[0]);
        t=asm.GetType("Classroom");
        using(var stream=asm.GetManifestResourceStream("Launcher.xaml")) ui=(Window)XamlReader.Load(stream);
        Field("ui").SetValue(null,ui);
        var pref=Path.Combine(Environment.CurrentDirectory,"obj","test-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(pref);
        Field("Home").SetValue(null,pref);
        Check((string)Call("ReadModel")=="T");
        Call("Wire");
        var menu=(ComboBox)ui.FindName("Seed");
        var code=(TextBox)ui.FindName("SeedCode");
        var number=(TextBox)ui.FindName("SeedNumber");
        var apply=(Button)ui.FindName("Apply");
        var panel=(Border)ui.FindName("Panel");
        var shown=(TextBlock)ui.FindName("Settings");
        Check(menu.Items.Count==5 && (int)menu.SelectedValue==3 && (int)Field("seed").GetValue(null)==3);
        Check(shown.Text.Contains("Q1MLQL") && number.Text=="1315517371");
        Hit("Options");
        Check(panel.Visibility==Visibility.Visible);
        menu.SelectedIndex=1;
        Check(!apply.IsEnabled && code.Text=="" && number.Text=="");
        foreach(var bad in new[]{"0","0000","a-b","A!","AB CD","5G24A25UXKXFG","ZZZZZZZZZZZZZZ","空白","1 --speed 5"}){
            code.Text=bad;
            Check(!apply.IsEnabled && number.Text=="" && !(bool)Call("ConfirmSettings"));
        }
        Hit("Live"); Hit("Compare");
        Check(panel.Visibility==Visibility.Visible && !(bool)Field("busy").GetValue(null) && (int)Field("seed").GetValue(null)==3);
        foreach(var bad in new[]{"0"," ","+44","1.0","-1","22A","18446744073709551616","33;who"}){
            number.Text=bad;
            Check(!apply.IsEnabled && code.Text=="" && !(bool)Call("ConfirmSettings"));
        }
        foreach(var pair in new[]{
            new[]{"1","1"},new[]{"10","35"},new[]{"62000002","389712312502"},
            new[]{"16B28M","62000002"},new[]{"Q1MLQL","1315517371"},
            new[]{"3I5MLEF4R0","277343935992060"},new[]{"3JZUV4J2D1","281474976710656"},
            new[]{"2QIJMIKEYSYQ8","9223372036854775808"},new[]{"5G24A25UXKXFF","18446744073709551615"}
        }){
            code.Text=" "+pair[0].ToLowerInvariant()+" ";
            Check(number.Text==pair[1] && apply.IsEnabled && (int)menu.SelectedValue==4);
            number.Text=" "+pair[1]+" ";
            Check(code.Text==pair[0] && apply.IsEnabled);
        }
        code.Text="3i5mlef4ro";
        Check(number.Text=="277343935992060");
        Hit("Apply");
        Check(panel.Visibility==Visibility.Collapsed && shown.Text.Contains("3I5MLEF4R0"));
        Check(((string[])Field("seeds").GetValue(null))[4]=="277343935992060");
        Hit("Options");menu.SelectedIndex=3;Check(code.Text=="3I5MLEF4R0");
        menu.SelectedIndex=4;Check(code.Text=="16B28M");
        menu.SelectedIndex=2;
        Check(code.Text=="" && number.Text=="" && apply.IsEnabled);
        Hit("Apply");Check((int)Field("seed").GetValue(null)==0 && shown.Text.Contains("每局随机"));
        Hit("Options");number.Text="62000019";
        Check(code.Text=="16B294" && (int)menu.SelectedValue==4);
        Hit("Apply");Check((int)Field("seed").GetValue(null)==4 && shown.Text.Contains("16B294"));
        Hit("Options"); Hit("Defaults");Hit("Apply");
        Check((int)Field("seed").GetValue(null)==3 && shown.Text.Contains("Q1MLQL") && number.Text=="1315517371");
        Console.WriteLine("PASS "+Path.GetFileName(args[0])+" paired input, preset/custom/random, boundaries, defaults and launch guards.");
        var student=(RadioButton)ui.FindName("Student");
        var teacher=(RadioButton)ui.FindName("Teacher");
        Check(teacher.IsChecked==true && student.IsChecked==false);
        student.IsChecked=true;
        Check(teacher.IsChecked==false && (string)Field("modelKey").GetValue(null)=="S" && (string)Call("ReadModel")=="S");
        Check(((Button)ui.FindName("Live")).ToolTip.ToString().Contains("19M"));
        var initial=(ComboBox)ui.FindName("Speed");
        var live=(ComboBox)ui.FindName("LiveRate");
        Check(initial.Items.Count==20 && live.Items.Count==20 && initial.SelectedIndex==2);
        for(int i=1;i<=20;i++){
            initial.SelectedIndex=i-1;
            Hit("Apply");
            Check((int)Field("speed").GetValue(null)==i);
        }
        Field("action").SetValue(null,"live");Call("SetBusy",true);
        Call("Line","@seed 1315517371");
        Check(ui.Title.Contains("Q1MLQL"));
        Check(!teacher.IsEnabled && !student.IsEnabled);
        Call("Line","@frame 0 1 75");
        Check(((TextBlock)ui.FindName("Status")).Text.Contains("19M"));
        Call("Line","@controls online-1001.logs");
        Check(live.SelectedIndex==19 && ((StackPanel)ui.FindName("RateBar")).IsEnabled);
        var dir=Path.Combine(Environment.CurrentDirectory,"obj","ui");
        Directory.CreateDirectory(dir);
        Field("rateDirectory").SetValue(null,dir);
        string start=Path.Combine(dir,"opening.start");
        Check(!PressF5() && !File.Exists(start));
        Call("Line","@opening ready");
        Check(PressF5() && File.ReadAllText(start)=="start");
        File.Delete(start);
        Check(!PressF5() && !File.Exists(start));
        Call("Line","@opening started");
        Console.WriteLine("PASS WPF F5 event only accepted once, after opening.ready.");
        Check(!File.Exists(start));
        Call("Line","@opening ready");
        Check(((Button)ui.FindName("Live")).IsEnabled && ((TextBlock)ui.FindName("LiveLabel")).Text.Contains("F5"));
        Hit("Live");
        Check(File.Exists(start) && !((Button)ui.FindName("Live")).IsEnabled);
        Call("Line","@opening started");
        Check(!((Button)ui.FindName("Live")).IsEnabled && ((TextBlock)ui.FindName("PauseHint")).Text.Contains("暂停"));
        File.Delete(start);
        string req=Path.Combine(dir,"rate.request");
        for(int i=1;i<=20;i++){
            live.SelectedIndex=i-1;
            Check(File.ReadAllText(req)==i.ToString());
        }
        Hit("RateMinus");Check(File.ReadAllText(req)=="19");
        Hit("RatePlus");Check(File.ReadAllText(req)=="20");
        live.SelectedIndex=0;Check(!((Button)ui.FindName("RateMinus")).IsEnabled);
        Hit("RateMax");Check(File.ReadAllText(req)=="20" && !((Button)ui.FindName("RatePlus")).IsEnabled);
        File.Delete(req);
        foreach(int r in new[]{20,11,2,1,13}){
            File.WriteAllText(Path.Combine(dir,"playback.state"),r+" 0 0 1");
            Call("SyncRate");Check(!File.Exists(req) && live.SelectedIndex==r-1);
        }
        string signal=Path.Combine(dir,Guid.NewGuid().ToString("N")+".flag");
        Field("signalPath").SetValue(null,signal);
        var check=(Button)ui.FindName("Check");
        Call("Line","@result 通关　·　第 51 层　·　正在展开得分明细…");
        Call("Line","@result 通关　·　第 51 层　·　1513 分　·　已暂停在得分明细，看完后点「关闭结算」");
        Check((string)check.Content=="关闭结算" && check.IsEnabled);
        Check(((TextBlock)ui.FindName("Status")).Text.Contains("1513 分"));
        Check(!File.Exists(signal) && ((StackPanel)ui.FindName("RateBar")).Visibility==Visibility.Collapsed);
        Hit("Check");Check(File.ReadAllText(signal)=="stop");File.Delete(signal);
        Field("stopping").SetValue(null,false);
        Call("SetBusy",false);
        Check(teacher.IsEnabled && student.IsEnabled);
        teacher.IsChecked=true;
        Check((string)Call("ReadModel")=="T" && (string)Field("modelKey").GetValue(null)=="T");
        var file=Path.Combine(pref,"model.txt");
        File.WriteAllText(file,"unknown");
        Check((string)Call("ReadModel")=="T");
        File.Delete(file);
        Directory.Delete(pref);
        Check((string)check.Content=="检查环境" && ((Button)ui.FindName("Live")).IsEnabled);
        Check(((StackPanel)ui.FindName("RateBar")).Visibility==Visibility.Collapsed);
        Check((int)Field("speed").GetValue(null)==20);
        Console.WriteLine("PASS "+Path.GetFileName(args[0])+" model selection, saved choice, game lock, speeds, score and dismissal.");
        app.Shutdown();
    }
}
