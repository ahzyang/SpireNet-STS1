"""Local raster plots. Data tables are in the companion JSON. No browser or external assets."""
from spec import *
from PIL import Image,ImageDraw,ImageFont
import io
BASE='#102D41';BLUE='#136F98';TEAL='#00796F';RED='#B14F31';FG='#415C6D';GRID='#D7E3EB';PALE='#F1F6F8'
def font(size,bold):
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts')+'/'+('msyhbd.ttc' if bold else 'msyh.ttc'),size)
def canvas(title,sub,tag,height=910):
    pic=Image.new('RGB',(1440,height),'white')
    draw=ImageDraw.Draw(pic)
    def t(x,y,msg,size=25,c=BASE,b=False,align='lm'):
        draw.text((x,y),str(msg),fill=c,font=font(size,b),anchor=align)
    draw.rectangle([0,0,1440,9],TEAL)
    t(64,56,'SPIRENET     /     A10     •     '+tag,21,TEAL,True)
    t(64,116,title,43,BASE,True)
    t(64,177,sub,24,FG)
    return pic,draw,t
def dump(p,path):
    buf=io.BytesIO();p.save(buf,format='PNG');write(path,buf.getvalue())
def old():
    data=read(R/'retrospective.json');d=data['a1']
    img,g,t=canvas('教师接管战斗后，挽回 759 局，也丢掉 518 局','同一组 8,192 个母种子，以纯学生为基准。每行比较两套完整策略。','A1.2    /    配对复核',840)
    middle=670;unit=.43
    t(64,259,'替换方式',23,FG,True)
    t(middle-40,259,'←  失去原胜局',23,RED,True,'rm')
    t(middle+40,259,'挽回原败局  →',23,TEAL,True)
    t(1272,259,'净胜率差',23,FG,True,'mm')
    g.line([(middle,300),(middle,621)],GRID,3)
    for i,(k,label) in enumerate([('TT-SS','全程教师'),('TS-SS','仅战斗'),('ST-SS','仅战斗外')]):
        q=d[k];h=350+107*i
        s=middle-q['right']*unit;e=middle+q['left']*unit
        t(64,h,label,28,BASE,True)
        g.rectangle([s,h-26,middle-2,h+26],RED);g.rectangle([middle+2,h-26,e,h+26],TEAL)
        t(s+15,h,q['right'],26,'white',True);t(e-15,h,q['left'],26,'white',True,'rm')
        t(1272,h-13,f"+{q['pp']:.2f} pp",29,BASE,True,'mm')
        t(1272,h+25,f"[{q['ci'][0]:.2f}, {q['ci'][1]:.2f}]",20,FG,False,'mm')
    g.rounded_rectangle([61,650,1378,786],18,PALE)
    t(88,691,'纯教师失败的 1,305 局中，纯学生赢下 543 局。',28,BASE,True)
    t(88,746,'pp 表示百分点。方括号为母种子配对 95% 区间。独赢局数不能直接归因于某一步决策。',22,FG)
    dump(img,R/'A1_paired.png')
def current():
    data=read(O/'report.json');q=data['contrasts']
    labels=[('TSS-STS','仅 C − 仅 P'),('TSS-SS','仅 C − 纯学生'),('STS-SS','仅 P − 纯学生'),('TS-SS','战斗全换 − 纯学生'),('I','C 与 P 交互')]
    plots=[(v,q[k]) for k,v in labels]
    if 'confirm' in data:plots.append(('单次改选 · 全体',data['confirm']['full']))
    size=len(plots)
    img,g,t=canvas('战斗接管与单次改选对通关率的影响','C 为双方都未提议用药或丢药的战斗状态，P 为任一方提议动药的战斗状态。','A2    /    冻结诊断',415+size*91)
    mx=max(2,math.ceil(max(abs(x) for _,v in plots for x in (v['ci'] or [v['pp']]))*1.1))
    proj=lambda x:716+365*x/mx
    for j in range(-2,3):
        pos=proj(j*mx/2);g.line([(pos,269),(pos,266+91*size)],'#839EAC' if j==0 else GRID,3 if not j else 1)
        t(pos,240,f'{j*mx/2:g}',21,FG,False,'mm')
    t(1270,238,'百分点  [95% 区间]',21,FG,True,'mm')
    for i,(label,v) in enumerate(plots):
        h=311+91*i
        t(63,h,label,24,BASE,True)
        col=TEAL if i<5 else BLUE
        if v['ci']:
            lo,hi=v['ci'];s=proj(lo);e=proj(hi)
            g.line([(s,h),(e,h)],col,5)
            for a in (s,e):g.line([(a,h-10),(a,h+10)],col,3)
        a1=proj(v['pp']);g.ellipse([a1-10,h-10,a1+10,h+10],col)
        t(1270,h-14,f"{v['pp']:+.2f}",25,col,True,'mm')
        t(1270,h+20,f'[{lo:+.2f}, {hi:+.2f}]' if v['ci'] else '无独赢，区间退化',20,FG,False,'mm')
    t(64,310+91*size,'单次改选比较同一局面先走教师或学生首选，后续均由学生决策。其他行来自独立的四组接管面板。',21,FG)
    t(64,355+91*size,'线段为母种子配对 bootstrap 95% 区间。混合策略的表现不能当作 19M 独立成绩。',21,FG)
    dump(img,O/'effects.png')
if __name__=='__main__':
    {'old':old,'current':current}[sys.argv[1]]()

