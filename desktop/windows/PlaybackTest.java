package spirenet.demo;
import java.nio.file.*;
import java.nio.charset.StandardCharsets;
public class PlaybackTest {
    static long time=1000000000L;
    static void check(boolean ok){ if(!ok)throw new AssertionError("at "+time); }
    static void send(Playback p,int bits){ p.keys(bits,true,true,time+=100000000L); }
    static void hit(Playback p,int bits){ send(p,bits); send(p,0); }
    public static void main(String[] args) throws Exception {
        for(int r=1;r<=20;r++){
            Path dir=Files.createDirectory(Paths.get(args[0],"opening"+r));
            Playback start=new Playback(r,dir,true);
            send(start,16);check(!start.paused());
            Files.write(dir.resolve("opening.wait"),new byte[]{52});
            for(int j=0;j<14;j++)send(start,16);
            check(start.paused() && start.title(time).contains("F5") && Files.isRegularFile(dir.resolve("opening.ready")));
            time+=3600000000000L;
            send(start,16);check(start.paused());
            hit(start,32);hit(start,64);check(start.paused());
            start.keys(16,false,true,time+=100000000L);send(start,16);check(start.paused());
            send(start,0);
            if(r%2==0){
                send(start,16);send(start,16);send(start,0);
            }else{
                Files.write(dir.resolve("opening.start"),new byte[]{49});
                start.keys(0,false,true,time+=100000000L);
            }
            check(!start.paused() && Files.isRegularFile(dir.resolve("opening.started")));
            check(new String(Files.readAllBytes(dir.resolve("opening.started")),StandardCharsets.US_ASCII).equals(r%2==0?"F5":"launcher"));
            hit(start,16);check(start.paused());hit(start,16);check(!start.paused());
            Playback v=new Playback(r,null);check(v.rate==r);
            for(int hz:new int[]{30,60,90,120,144,240}){
                FramePacer pacer=new FramePacer(r);pacer.refresh(hz);
                int cap=pacer.cap(),steps=0;
                for(int n=0;n<cap*4;n++){
                    pacer.begin(1_000_000_000L+Math.round(n*1_000_000_000d/cap),true);
                    steps+=pacer.ticks;
                }
                check(Math.abs(steps-240*r)<=1);
                pacer.freeze();check(pacer.ticks==0 && pacer.animation==0);
            }
        }
        Playback p=new Playback(1,Paths.get(args[0]));
        for(int r=2;r<=20;r++){
            send(p,Playback.FASTER);send(p,Playback.FASTER);check(p.rate==r);send(p,0);
        }
        hit(p,Playback.FASTER);check(p.rate==20);
        for(int r=19;r>=1;r--){hit(p,Playback.SLOWER);check(p.rate==r);}
        hit(p,Playback.SLOWER);check(p.rate==1);
        hit(p,Playback.FAST);check(p.rate==20 && p.title(time).contains("20×"));
        for(int i=0;i<4;i++){hit(p,1<<i);check(p.rate==i+1);}
        hit(p,16);check(p.paused());hit(p,Playback.FAST);check(p.paused() && p.rate==20);
        hit(p,32);check(p.phase==Playback.STEP);p.reply(false,time);check(p.paused());
        hit(p,16);check(!p.paused());hit(p,64);p.reply(true,time);check(p.paused());
        hit(p,64);hit(p,16);check(!p.paused() && !p.rewards);
        p.keys(Playback.SLOWER,false,true,time);send(p,Playback.SLOWER);check(p.rate==20);send(p,0);
        for(String s:new String[]{"9","21","0","x","9999","7"}){
            Files.write(Paths.get(args[0],"rate.request"),s.getBytes(StandardCharsets.US_ASCII));
            p.keys(0,false,true,time+=100000000L);check(p.rate==(s.equals("7")?7:9));
        }
        for(String result:new String[]{"win","loss"}){
            Path dir=Files.createDirectory(Paths.get(args[0],result));
            Playback q=new Playback(20,dir);
            hit(q,16);check(q.paused());
            Files.write(dir.resolve("result.phase"),"advance".getBytes(StandardCharsets.US_ASCII));
            send(q,0);check(!q.paused() && !q.needsDetails());
            Files.write(dir.resolve("result.phase"),result.getBytes(StandardCharsets.US_ASCII));
            send(q,0);check(q.needsDetails() && !q.paused());
            time+=90000000000L;
            hit(q,16);check(q.needsDetails() && !q.paused());
            q.scoresReady(time,123,0,8);send(q,0);check(!q.paused());
            q.scoresReady(time,123,8,8);send(q,0);check(q.paused());
            for(int bit=1;bit<=Playback.FASTER;bit*=2){
                time+=3600000000000L;
                hit(q,bit);check(q.paused() && !q.rewards && q.title(time).contains("123"));
            }
            check(new String(Files.readAllBytes(dir.resolve("details.ready")),StandardCharsets.US_ASCII).equals("123 8 8"));
        }
        System.out.println("PASS: 20 rates, input, 120 clock cases, both endings, wait for score, ten hours of simulated held time per result.");
    }
}
