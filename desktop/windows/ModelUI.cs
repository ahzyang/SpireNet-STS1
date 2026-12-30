using System;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;

partial class Classroom {
    static string modelKey = "T";
    // Calculate this lazily because partial-class initialization order is unspecified.
    static string ModelFile(){return Path.Combine(Home,"model.txt");}
    static string ModelLabel(){return modelKey=="S"?"19M 学生":"4M 教师";}
    static string ReadModel(){
        var path=ModelFile();
        try{
            if(File.Exists(path) && new FileInfo(path).Length<=16 && File.ReadAllText(path).Trim()=="S")return "S";
        }catch(IOException){}catch(UnauthorizedAccessException){}
        return "T";
    }
    static void SelectPlayer(string key) {
        if(busy)return;
        modelKey=key;
        Btn("Live").ToolTip="打开本机 Steam 一代游戏，由 "+ModelLabel()+"模型操作";
        try {
            Directory.CreateDirectory(Home);
            File.WriteAllText(ModelFile(),modelKey,Encoding.ASCII);
            Status("已选 "+ModelLabel()+"模型。「一键实战」也会使用这个选择。");
        }catch(Exception){
            Status("已选 "+ModelLabel()+"模型，但本机无法保存选择。请从这里启动实战。",true);
        }
    }
    static void WireModels(){
        Txt("ModelIntro").Visibility=Visibility.Collapsed;
        Get<StackPanel>("Models").Visibility=Visibility.Visible;
        var teacher=Get<RadioButton>("Teacher");
        var student=Get<RadioButton>("Student");
        (modelKey=="S"?student:teacher).IsChecked=true;
        Btn("Live").ToolTip="打开本机 Steam 一代游戏，由 "+ModelLabel()+"模型操作";
        teacher.Checked+=(s,e)=>SelectPlayer("T");
        student.Checked+=(s,e)=>SelectPlayer("S");
    }
}
