using System;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;

partial class Classroom {
    // Keep batch preset ids 0–2 compatible with older diagnostics.
    const int RandomSeed=0, ReplaySeed=1, LessonSeed=2, Quick=3, Custom=4;
    const string Alphabet="0123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";
    static readonly string[] seeds={"","277343935992060","62000002","1315517371",""};
    static int seed=Quick;
    static bool editingSeed, inputIsNumber;
    static string normalTitle;
    static bool awaitingStart;
    static TextBox CodeBox {get{return Get<TextBox>("SeedCode");}}
    static TextBox NumberBox {get{return Get<TextBox>("SeedNumber");}}
    static int SelectedSeed {get{return (int)((ComboBoxItem)Pick("Seed").SelectedItem).Tag;}}

    static void ResetOpening(){
        awaitingStart=false;
        Txt("LiveLabel").Text="启动 AI 实战";
        Txt("PauseHint").Text="暂停 / 继续";
        Btn("Live").ToolTip="由 "+ModelLabel()+"模型实战，进入涅奥的初始奖励页后按 F5 开始。";
    }
    static void OpeningStatus(bool ready){
        ResetOpening();
        awaitingStart=ready;
        Btn("Live").IsEnabled=ready;
        if(ready){
            Txt("LiveLabel").Text="开始演示  F5";
            Txt("PauseHint").Text="开始演示";
            Btn("Live").ToolTip="在游戏或演示中心按 F5，也可以点此开始。";
            Status("已停在涅奥的初始奖励页。按 F5 或点击「开始演示」，由 "+ModelLabel()+"模型选择奖励。");
        } else Status("演示已开始。游戏中按 F5 暂停或继续。");
    }
    static void RequestStart(){
        if(!awaitingStart || !busy || stopping || action!="live" || rateDirectory==null)return;
        try{
            File.WriteAllText(Path.Combine(rateDirectory,"opening.start"),"start");
            awaitingStart=false;
            Btn("Live").IsEnabled=false;
            Status("正在开始演示…");
        }catch(IOException){ Status("未能发送开始指令，请在游戏窗口按 F5。",true); }
        catch(UnauthorizedAccessException){ Status("无法写入演示目录，请在游戏窗口按 F5。",true); }
    }

    static string ToGameCode(ulong value){
        string s="";
        do { s=Alphabet[(int)(value%35)]+s; value/=35; } while(value!=0);
        return s;
    }
    static bool ParseCode(string raw,out ulong value){
        value=0;
        string s=raw.Trim().ToUpperInvariant().Replace('O','0');
        if(s.Length==0 || s.Length>13)return false;
        foreach(char ch in s){
            int n=Alphabet.IndexOf(ch);
            if(n<0 || value>(ulong.MaxValue-(ulong)n)/35)return false;
            value=value*35+(ulong)n;
        }
        return value!=0;
    }
    static bool ParseNumber(string raw,out ulong value){
        value=0;
        string s=raw.Trim();
        if(s.Length==0 || s.Length>20)return false;
        foreach(char ch in s)if(ch<'0'||ch>'9')return false;
        return ulong.TryParse(s,NumberStyles.None,CultureInfo.InvariantCulture,out value) && value!=0;
    }
    static string PresetCode(int index) {
        return seeds[index]==""?"":ToGameCode(ulong.Parse(seeds[index],CultureInfo.InvariantCulture));
    }
    static string SeedCaption(){
        switch(seed) {
            case RandomSeed: return "每局随机";
            case Quick: return "快速通关  "+PresetCode(Quick);
            case LessonSeed: return "课堂示例  "+PresetCode(LessonSeed);
            case ReplaySeed: return "实战复盘  "+PresetCode(ReplaySeed);
            default: return "自定义  "+PresetCode(Custom);
        }
    }
    static void DisplayRunSeed(string text){
        ulong value;
        if(!ParseNumber(text,out value))return;
        string code=ToGameCode(value);
        RunUI(delegate{
            if(busy && (action=="live" || action=="compare"))
                ui.Title=normalTitle+"   ·   种子 "+code;
        });
    }
    static void Hint(string text,bool error=false){
        Txt("SeedHint").Text=text;
        Txt("SeedHint").Foreground=Ink(error?"#FFB49A":"#BFD4E9");
        Btn("Apply").IsEnabled=!error;
    }
    static void SetSeedEditor(int id){
        editingSeed=true;
        try {
            Pick("Seed").SelectedValue=id;
            inputIsNumber=false;
            CodeBox.Text=PresetCode(id);
            NumberBox.Text=seeds[id];
            if(id==RandomSeed)Hint("每局重新生成。也可直接在上面输入自定义种子。");
            else if(id==Custom && CodeBox.Text=="") {
                Hint("填任意一栏即可，另一栏会自动换算。");
                Btn("Apply").IsEnabled=false;
            }
            else Hint("修改任意一栏即可自定义，两栏自动换算。");
        } finally { editingSeed=false; }
    }
    static bool SyncSeed(bool fromNumber){
        if(editingSeed)return false;
        editingSeed=true;
        try{
            inputIsNumber=fromNumber;
            Pick("Seed").SelectedValue=Custom;
            ulong value;
            bool valid=fromNumber?ParseNumber(NumberBox.Text,out value):ParseCode(CodeBox.Text,out value);
            if(fromNumber)CodeBox.Text=valid?ToGameCode(value):"";
            else NumberBox.Text=valid?value.ToString(CultureInfo.InvariantCulture):"";
            if(!valid){
                Hint(fromNumber?"请填 1 到 18446744073709551615 之间的整数。":"请填有效的非零游戏种子，最多 13 位字母或数字。",true);
            } else if(!fromNumber && CodeBox.Text.ToUpperInvariant().Contains("O")){
                Hint("字母 O 按数字 0 处理。游戏种子为 "+ToGameCode(value)+"。");
            } else Hint("已换算。实战和双模型离线对照都使用这个种子。");
            return valid;
        }finally{editingSeed=false;}
    }
    static bool CommitSeed(){
        int selection=SelectedSeed;
        if(selection==Custom){
            if(!SyncSeed(inputIsNumber))return false;
            ulong value;
            if(!ParseNumber(NumberBox.Text,out value))return false;
            seeds[Custom]=value.ToString(CultureInfo.InvariantCulture);
        }
        seed=selection;
        ui.Title=normalTitle;
        return true;
    }
    static void WireSeeds(){
        normalTitle=ui.Title;
        Btn("Live").Click+=(s,e)=>{if(awaitingStart)RequestStart();};
        ui.PreviewKeyDown+=(s,e)=>{
            if(awaitingStart && e.Key==Key.F5){e.Handled=true;if(!e.IsRepeat)RequestStart();}
        };
        Status("启动实战后会停在涅奥的初始奖励页。准备好时按 F5 开始演示。");
        Get<Border>("Panel").Width=435;
        Get<Border>("Panel").Padding=new Thickness(24,16,24,16);
        Get<Grid>("SeedFields").Visibility=Visibility.Visible;
        Txt("SeedScope").Visibility=Visibility.Visible;
        var menu=Pick("Seed");
        menu.Items.Clear();
        menu.SelectedValuePath="Tag";
        menu.Items.Add(new ComboBoxItem{Tag=Quick,Content="快速通关  ·  "+PresetCode(Quick)+"   （默认）"});
        menu.Items.Add(new ComboBoxItem{Tag=Custom,Content="自定义种子"});
        menu.Items.Add(new ComboBoxItem{Tag=RandomSeed,Content="每局随机"});
        menu.Items.Add(new ComboBoxItem{Tag=ReplaySeed,Content="实战复盘同款  ·  "+PresetCode(ReplaySeed)});
        menu.Items.Add(new ComboBoxItem{Tag=LessonSeed,Content="课堂对照示例  ·  "+PresetCode(LessonSeed)});
        menu.SelectionChanged+=(s,e)=>{
            if(editingSeed || e.AddedItems.Count==0)return;
            int id=(int)((ComboBoxItem)e.AddedItems[0]).Tag;
            SetSeedEditor(id);
            if(id==Custom){CodeBox.Focus();CodeBox.SelectAll();}
        };
        CodeBox.TextChanged+=(s,e)=>SyncSeed(false);
        NumberBox.TextChanged+=(s,e)=>SyncSeed(true);
        foreach(var box in new[]{CodeBox,NumberBox}){
            box.GotKeyboardFocus+=(s,e)=>((TextBox)s).SelectAll();
            box.PreviewMouseLeftButtonDown+=(s,e)=>{
                var text=(TextBox)s;
                if(!text.IsKeyboardFocusWithin){e.Handled=true;text.Focus();}
            };
            box.PreviewKeyDown+=(s,e)=>{if(e.Key==Key.Enter){e.Handled=true;ConfirmSettings();}};
        }
        Btn("Options").ToolTip="调整进阶、初始倍速和种子。支持游戏种子或十进制编号。";
    }
}
