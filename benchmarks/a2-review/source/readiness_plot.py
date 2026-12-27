from charts import *
import datetime,statistics
def make():
    v=defaultdict(list)
    with (L/'readiness.jsonl').open('rb') as f:
        for line in f:
            d=json.loads(line);v[int((d['mono']-START['mono'])//60)].append(d)
    pic,g,t=canvas('等待期间的系统内存余量','每分钟取中位数，空白表示该分钟没有等待采样。启动保护按实时读数判断。','A2    /    启动记录',995)
    left=173;right=1348;proj=lambda m:left+(right-left)*m/440
    for k,title,gate,lo,hi,y0,grid in [('commit_free_mib','系统提交余量',13312,9500,14000,285,[10000,11000,12000,13000,14000]),
        ('ram_free_mib','可用物理内存',4608,0,6000,661,[0,1500,3000,4500,6000])]:
        line=lambda z:y0+211-211*(max(lo,min(hi,z))-lo)/(hi-lo)
        t(64,y0-51,title+'（MiB）',25,BASE,True)
        t(1348,y0-51,'启动门槛  '+f'{gate:,} MiB',24,RED,True,'rm')
        for num in grid:
            y=line(num);g.line([(left,y),(right,y)],GRID,1);t(left-22,y,f'{num:,}',19,FG,False,'rm')
        for j in range(left,right-1,13):
            g.line([(j,line(gate)),(j+7,line(gate))],RED,3)
        last=None
        for i,entries in v.items():
            data=[d[k] for d in entries];x=proj(i+.5);med=statistics.median(data)
            g.line([(x,line(min(data))),(x,line(max(data)))],'#A9C9D5',2)
            if last and i==last[0]+1:g.line([last[1],(x,line(med))],BLUE,3)
            last=(i,(x,line(med)))
        for m in [0,60,120,180,240,300,360,440]:
            when=datetime.datetime.fromtimestamp(START['wall']+m*60).strftime('%H:%M')
            t(proj(m),y0+241,when,18,FG,False,'mm')
    t(64,955,'浅色线为分钟内范围。上图低于 9,500 MiB 的数据贴底显示。未加载模型，不能据此估算推理峰值。',21,FG)
    dump(pic,O/'readiness.png')
if __name__=='__main__':make()
