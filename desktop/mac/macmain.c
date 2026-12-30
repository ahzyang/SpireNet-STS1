// Finder entry. Deploy a signed application's sealed CPU runtime to this user's Library.
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include <errno.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdarg.h>
#include "build.h"
extern int _NSGetExecutablePath(char *buf,uint32_t *len);

static int run(char *const a[]) {
    pid_t pid=fork();
    if(pid<0)return -1;
    if(pid==0){execv(a[0],a);_exit(127);}
    int status;
    while(waitpid(pid,&status,0)<0)if(errno!=EINTR)return -1;
    return WIFEXITED(status)?WEXITSTATUS(status):126;
}
static void fail(char *msg) {
    char *args[]={"/usr/bin/osascript","-e","on run argv","-e",
      "display alert \"SpireNet  ·  一键实战\" message (item 1 of argv) as warning buttons {\"好\"} default button 1",
      "-e","end run",msg,NULL};
    run(args);exit(1);
}
static void path(char *out,const char *fmt,...) {
    va_list vl; va_start(vl,fmt);int n=vsnprintf(out,PATH_MAX,fmt,vl);va_end(vl);
    if(n<0||n>=PATH_MAX)fail("路径过长，请将应用移至本机「应用程序」文件夹。");
}
static void ensure(char *p) {
    struct stat st;
    if((mkdir(p,0700)&&errno!=EEXIST)||lstat(p,&st)||!S_ISDIR(st.st_mode)||st.st_uid!=getuid())
        fail("无法创建用户专用的演示目录，请检查磁盘剩余空间和写入权限。");
}
static int valid(char *filename) {
    int fd=open(filename,O_RDONLY);
    if(fd<0)return 0;
    struct stat st;
    if(fstat(fd,&st)||st.st_size!=ARCHIVE_SIZE){close(fd);return 0;}
    void *b=mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
    if(b==MAP_FAILED)return 0;
    typedef unsigned char *(*digest_fn)(const void*,unsigned int,unsigned char*);
    digest_fn digest=(digest_fn)dlsym(RTLD_DEFAULT,"CC_SHA256");
    if(!digest)digest=(digest_fn)dlsym(dlopen("/usr/lib/system/libcommonCrypto.dylib",RTLD_LAZY),"CC_SHA256");
    unsigned char h[32];char hex[65];
    int ok=digest && digest(b,(unsigned int)st.st_size,h);
    munmap(b,st.st_size);
    if(!ok)return 0;
    for(int i=0;i<32;i++)sprintf(hex+2*i,"%02x",h[i]);
    return !strcmp(hex,ARCHIVE_SHA);
}
int main(int argc,char **argv) {
    umask(0077);
    char exe[PATH_MAX],resource[PATH_MAX],base[PATH_MAX],lib[PATH_MAX],temp[PATH_MAX],python[PATH_MAX],gui[PATH_MAX],lock[PATH_MAX],log[PATH_MAX],icon[PATH_MAX];
    uint32_t len=sizeof(exe);const char *home=getenv("HOME");
    if(!home||!*home||_NSGetExecutablePath(exe,&len)||!strrchr(exe,'/'))fail("无法识别应用路径。请先完整解压。");
    *strrchr(exe,'/')=0;
    path(resource,"%s/../Resources/SpireNet.zip",exe);
    path(icon,"%s/../Resources/SpireNet.icns",exe);
    path(base,"%s/Library/Application Support/SpireNet Classroom",home);ensure(base);
    path(lib,"%s/runtime-%.16s",base,ARCHIVE_SHA);
    path(lock,"%s/setup.lock",base);
    int guard=open(lock,O_RDWR|O_CREAT|O_NOFOLLOW,0600);
    if(guard<0||flock(guard,LOCK_EX)!=0)fail("无法锁定启动目录。");
    path(log,"%s/launcher.log",base);
    int fd=open(log,O_WRONLY|O_APPEND|O_NOFOLLOW|O_CREAT,0600);
    if(fd>=0){dup2(fd,1);dup2(fd,2);if(fd>2)close(fd);}
    path(python,"%s/python/bin/python3.12",lib);
    path(gui,"%s/app/gui.py",lib);
    if(access(python,X_OK)||access(gui,R_OK)){
        if(!valid(resource))fail("应用内容校验失败，请用 Mac 的「归档实用工具」重新解压完整的 ZIP 包。");
        path(temp,"%s/setup-XXXXXX",base);
        if(!mkdtemp(temp))fail("无法建立临时目录。");
        char *unpack[]={"/usr/bin/ditto","-x","-k",resource,temp,NULL};
        if(run(unpack))fail("运行环境解压失败，请为当前用户预留至少 1.5 GB 空间。");
        struct stat st;
        if(!lstat(lib,&st)){
            char old[PATH_MAX];path(old,"%s/incomplete-%s",base,strrchr(temp,'/')+1);
            if(rename(lib,old))fail("无法保留之前未完整展开的副本，请检查目录权限。");
        }
        if(rename(temp,lib)||access(python,X_OK)||access(gui,R_OK))fail("部署未完成，请检查本机用户目录的可用空间和权限。");
    }
    ensure(lib);
    flock(guard,LOCK_UN);close(guard);
    if(chdir(lib))fail("无法打开部署目录。");
    setenv("SPIRE_MAC_ROOT",base,1);setenv("SPIRE_MAC_ICON",icon,1);
    setenv("LANG","en_US.UTF-8",1);setenv("LC_CTYPE","UTF-8",1);
    setenv("PATH","/usr/bin:/bin:/usr/sbin:/sbin",1);
    unsetenv("PYTHONHOME");unsetenv("PYTHONPATH");unsetenv("VIRTUAL_ENV");
    if(argc==2&&!strcmp(argv[1],"--self-test")){
        char check[PATH_MAX];path(check,"%s/app/mac_entry.py",lib);
        char *a[]={python,"-I","-B","-u","-X","utf8",check,"protocol",NULL};
        return run(a);
    }
    char starter[PATH_MAX];path(starter,"%s/app/start.py",lib);
    char *a[]={python,"-I","-B","-u","-X","utf8",starter,NULL};
    int rc=run(a);
    if(rc)fail("控制窗口未能正常退出。请在访达中打开 ~/Library/Application Support/SpireNet Classroom/launcher.log 查看详情。");
    return rc;
}
