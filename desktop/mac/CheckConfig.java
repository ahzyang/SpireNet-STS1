import java.io.File;
import com.evacipated.cardcrawl.modthespire.lib.SpireConfig;
public class CheckConfig {
    public static void main(String[] args) throws Exception {
        System.setProperty("os.name","Mac OS X");
        System.setProperty("user.home",new File(args[0]).getAbsolutePath());
        String file=new File(SpireConfig.makeFilePath("CommunicationMod","config")).toPath().normalize().toString();
        System.out.println(file);
        if(!file.replace('\\','/').endsWith("/Library/Preferences/ModTheSpire/CommunicationMod/config.properties"))
            throw new AssertionError("MTS Mac configuration mismatch");
    }
}
