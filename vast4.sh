#!/usr/bin/env bash
# Send only k16-m20 and k32-m10 to Vast 65846700. Run from Windows Git Bash or Hyperstack.
# status (default) is read-only. switch may interrupt the identified original single-stream job.
# start never interrupts an existing transfer. Both launch commands detach on Hyperstack.
set -euo pipefail
action=${1:-status}
case "$action" in start|switch|status) ;; *) echo 'bash vast4.sh [status|switch|start]' >&2; exit 2;; esac
if [[ ${2:-} != --sender && ( $OSTYPE == msys* || $OSTYPE == cygwin* || ! -d /data/repeat_sft/runs/structure-fps-320x30-s42 ) ]]; then
    exec ssh -T -o ForwardAgent=no -o ClearAllForwardings=yes -o RemoteCommand=none \
        -o ConnectTimeout=45 hyperstack "bash -s -- $action --sender" < "$0"
fi
export PYTHONUTF8=1
python3 -u - "$action" <<'PY'
import concurrent.futures as cf
import threading
import fcntl, json, os, re, shlex, shutil, signal, stat, subprocess as sp, sys, time, traceback
from pathlib import Path

home = Path.home()
base = Path('/data/repeat_sft/runs/structure-fps-320x30-s42')
runs = ('k16-m20', 'k32-m10')
peer = 'root@191.44.123.3'
endpoint = '191.44.123.3:31249'
target = peer + ':' + str(base) + '/'
key = home / '.ssh/vast_rsync'
oldlog = home / 'rsync-vast-65846700-k16-k32.log'
out = home / 'vast4-65846700'
log = out / 'transfer.log'
ssh = ['ssh','-T','-S','none','-p','31249','-i',str(key),'-o','IdentitiesOnly=yes',
       '-o','IdentityAgent=none','-o','ForwardAgent=no','-o','BatchMode=yes',
       '-o','StrictHostKeyChecking=yes','-o','Compression=no','-o','ConnectTimeout=30',
       '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=6']
common = ['rsync','--partial-dir=.rsync-partial',
          '--timeout=300','-e',shlex.join(ssh)]
locks = []

messages = threading.Lock()
def note(*args):
    with messages:
        print(time.strftime('%F %T'), *args, flush=True)

def lock(path):
    fp = open(path, 'a')
    try:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        return False
    locks.append(fp)
    return True

def acked():
    # Count sender-side TCP acknowledgements only for SSH running rsync to this run directory.
    sample = {}
    try:
        data = sp.check_output(['ss','-Htinp','dst',endpoint], text=True, stderr=sp.DEVNULL, timeout=6)
    except (OSError,sp.SubprocessError): return sample
    for block in re.split(r'(?m)(?=^[ \t]*ESTAB\s)', data):
        hit = re.search(r'pid=(\d+).*?bytes_acked:(\d+)', block, re.S)
        if not hit: continue
        pid, value = hit.groups()
        try:
            cmd = Path('/proc',pid,'cmdline').read_bytes().replace(b'\0',b' ')
        except OSError: continue
        if b'rsync' in cmd and b'--server' in cmd and os.fsencode(base) in cmd:
            sample[pid] = int(value)
    return sample

def status():
    if log.exists():
        print(log)
        with log.open('rb') as fp:
            fp.seek(max(0,log.stat().st_size-4096))
            print('\n'.join(fp.read().decode('utf8','replace').splitlines()[-9:]))
        for p in sorted(out.glob('lane-*.log')):
            with p.open('rb') as fp:
                fp.seek(max(0,os.fstat(fp.fileno()).st_size-2048))
                rows = fp.read().decode('utf8','replace').splitlines()
                if rows: print(p.stem, rows[-1].strip()[:180])
    else: print('未见四路日志。')
    if not shutil.which('ss'): return
    first = acked()
    if first:
        print('采样 10 秒，统计仍在传输的 rsync 连接…')
        start = time.monotonic()
        time.sleep(10)
        second = acked()
        shared = first.keys() & second.keys()
        if shared:
            speed = sum(second[p]-first[p] for p in shared)/(time.monotonic()-start)/1e6
            print('持续在线的 %d 条连接合计 %.3f MB/s （SSH 确认字节，含协议开销）' % (len(shared),speed))
        else: print('采样时连接切换或已结束。')
    else: print('此刻未见对应的数据连接，请以日志为准。')

def is_child(child, parent):
    try:
        if child.stat().st_uid!=os.getuid(): return False
        ppid = (child/'stat').read_bytes().rsplit(b') ',1)[1].split()[1]
        return ppid==parent.name.encode()
    except (OSError, IndexError): return False

def stop_original():
    # The earlier launcher holds fd 9 on the common lock and has stdout pointing to oldlog.
    # Verify wrapper, cwd, both run names, destination, and child. Never signal a saved PID.
    choices = []
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid != os.getuid() or not (p/'fd/9').samefile(str(oldlog)+'.lock'): continue
            if not (p/'fd/1').samefile(oldlog) or not (p/'cwd').samefile(base): continue
            args = (p/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            if len(args)<6 or os.path.basename(args[0]) != b'bash' or args[1]!=b'-c': continue
            if args[-1]!=target.encode() or b'--partial-dir=.rsync-partial' not in args[2]: continue
            if not all(s in args[2] for s in (b'k16-m20',b'k32-m10',b'transfer exit=',b'rsync exit=')): continue
            for child in Path('/proc').glob('[0-9]*'):
                if not is_child(child,p): continue
                cmd = (child/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
                if not cmd: continue
                is_copy = (os.path.basename(cmd[0]) == b'rsync' and
                           cmd[-3:]==[os.fsencode(r) for r in (*runs,target)] and
                           b'--partial-dir=.rsync-partial' in cmd and b'--info=progress2' in cmd)
                is_wait = os.path.basename(cmd[0]) == b'sleep' and cmd[1:]==[b'30']
                if is_copy or is_wait: choices.append((p,child,cmd))
        except (OSError,ValueError): continue
    if len(choices)!=1:
        raise SystemExit('原锁被占用，但无法唯一确认旧版任务。未发送信号，请稍后再试。')
    parent, child, cmd = choices[0]
    if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
        raise SystemExit('系统缺少安全进程句柄支持，未停止原任务。')
    fd = os.pidfd_open(int(child.name))
    try:
        if (child/'cmdline').read_bytes().rstrip(b'\0').split(b'\0') != cmd or \
           not is_child(child,parent) or \
           not (parent/'fd/9').samefile(str(oldlog)+'.lock'):
            raise SystemExit('原任务状态已变化，请重新运行 switch。')
        print('只请求旧版任务的子进程退出，PID',child.name)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    finally: os.close(fd)
    for i in range(45):
        time.sleep(1)
        if lock(str(oldlog)+'.lock'): return
    raise SystemExit('原锁尚未释放，未启动并发写入。稍后再查 status 或重新 switch。')

def preflight(require_idle=False):
    # Metadata only. Check the instance before considering any interruption of the existing task.
    remote = r"""
import os, sys, shutil, json, socket, stat
idle, base, *runs = sys.argv[1:]
os.chdir(base)
actual = os.getenv('CONTAINER_ID') or os.getenv('VAST_CONTAINERLABEL') or socket.gethostname()
if actual not in ['65846700','C.65846700'] or not shutil.which('rsync') or not os.access('.',os.W_OK):
    raise SystemExit('Unexpected instance or rsync unavailable: '+str(actual))
if idle == '1':
    for pid in os.listdir('/proc'):
        if not pid.isdigit(): continue
        try:
            with open('/proc/'+pid+'/comm') as fp:
                if fp.read().strip() != 'rsync': continue
            with open('/proc/'+pid+'/cmdline','rb') as fp: args = fp.read().split(b'\0')
        except OSError: continue
        if b'--server' in args and any(a.rstrip(b'/') == os.fsencode(base) for a in args):
            raise SystemExit('Vast 上仍有此目录的 rsync 接收进程。稍后再运行 start。')
found = {}
for folder in runs:
    if os.path.islink(folder): raise SystemExit('Target is a symlink: '+folder)
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d != '.rsync-partial']
        for f in files:
            path = os.path.join(root,f)
            try: s = os.lstat(path)
            except FileNotFoundError: continue
            if stat.S_ISREG(s.st_mode): found[path] = [s.st_size, int(s.st_mtime)]
print('VAST4_META='+json.dumps(found, ensure_ascii=True))
"""
    line = shlex.join(['python3','-c',remote,str(int(require_idle)),str(base),*runs])
    raw = sp.check_output(ssh+[peer,line], stdin=sp.DEVNULL, timeout=75)
    return json.loads(next(row[11:] for row in raw.splitlines() if row.startswith(b'VAST4_META=')))

def plan(existing):
    # Assign each relative pathname to one lane. The metadata only affects balancing.
    # All names are passed to rsync, which makes the final decision on skipping unchanged files.
    entries = []
    def visit(folder):
        with os.scandir(folder) as it:
            for item in it:
                if item.name == '.rsync-partial': continue
                if item.is_dir(follow_symlinks=False):
                    visit(item.path)
                else:
                    s = item.stat(follow_symlinks=False)
                    cost = 0 if existing.get(item.path)==[s.st_size,int(s.st_mtime)] else s.st_size
                    entries.append((cost,os.fsencode(item.path)))
    for folder in runs: visit(folder)
    jobs = [[] for _ in range(4)]
    loads = [0]*4
    for size,name in sorted(entries, reverse=True):
        i = min(range(4), key=lambda n: (loads[n],len(jobs[n]),n))
        jobs[i].append(name)
        loads[i] += size
    return [(i+1, b''.join(f+b'\0' for f in sorted(names)), loads[i])
            for i,names in enumerate(jobs) if names]

def sync(args, stream, label):
    for attempt in range(1,5):
        code = sp.call(common+args, stdin=sp.DEVNULL, stdout=stream, stderr=stream,
                       pass_fds=tuple(f.fileno() for f in locks))
        if not code: return
        if code not in (10,12,30,35,255) or attempt==4:
            raise RuntimeError('%s rsync exit=%d' % (label,code))
        note(label,'exit=%d，20 秒后重试（%d/4）' % (code,attempt))
        time.sleep(20)

def lane(job):
    n,items,size = job
    listing = out / ('files-%s.nul'%n)
    listing.write_bytes(items)
    with (out/('lane-%s.log'%n)).open('wb', buffering=0) as stream:
        note('lane',n,'待传文件尺寸约 %.2f GB'%(size/1e9))
        sync(['-a','--no-owner','--no-group','--no-recursive','--omit-dir-times','--no-implied-dirs',
              '--from0','--files-from='+str(listing),'--info=progress2','--outbuf=L',
              './',target],stream,'lane %d'%n)
        stream.write(b'\nLANE_OK\n')
        note('lane',n,'完成')

def work():
    os.nice(19)
    note("已取得独占锁，复核 Vast 实例及剩余文件…")
    if shutil.which('ionice'):
        sp.run(['ionice','-t','-c','3','-p',str(os.getpid())],check=False)
    jobs = plan(preflight(require_idle=True))
    if not jobs: raise RuntimeError('未找到源文件。')
    note('预建目录，保留已有文件。')
    sync(['-a','--no-owner','--no-group','--omit-dir-times','--include=*/','--exclude=*',*runs,target],sys.stdout,'directories')
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lane,jobs))
    note('四路复制结束，正在复查完整目录。')
    sync(['-a','--no-owner','--no-group',*runs,target],sys.stdout,'finish')
    check = out/'verify.txt'
    with check.open('wb') as fp:
        for attempt in range(4):
            fp.seek(0)
            fp.truncate()
            rc=sp.call(common+['-rcln','--itemize-changes',*runs,target],stdin=sp.DEVNULL,
                     stdout=fp,stderr=sys.stderr,pass_fds=tuple(f.fileno() for f in locks))
            if rc==0: break
            if attempt==3 or rc not in (10,12,30,35,255): raise RuntimeError('verify exit=%d'%rc)
            time.sleep(20)
    if check.stat().st_size:
        raise RuntimeError('校验有差异，请查看 '+str(check)+'。未删除任何文件。')
    note('TRANSFER_OK k16-m20 k32-m10 checksum')

def main():
    if sys.argv[1]=='status':
        status()
        return
    os.umask(0o077)
    os.chdir(base)
    for folder in runs:
        if not Path(folder).is_dir() or Path(folder).is_symlink(): raise SystemExit('请检查 '+folder)
    if not key.is_file() or not shutil.which('rsync'): raise SystemExit('请检查 Hyperstack 的密钥及 rsync。')
    out.mkdir(exist_ok=True)
    if not lock(out/'launcher.lock'): raise SystemExit('四路任务已提交，请查看 status。')
    if not lock(str(oldlog)+'.lock'):
        if sys.argv[1]!='switch': raise SystemExit('仍有旧任务。只有 switch 会尝试安全切换。')
        if not plan(preflight()): raise SystemExit('未找到文件，保留原任务。')
        if not lock(str(oldlog)+'.lock'): stop_original()
    for n in range(1,5):
        (out/('lane-%d.log'%n)).write_text('等待启动\n')
    sys.stdout.flush()
    sys.stderr.flush()
    with open(log,'w') as lf:
        signal.signal(signal.SIGHUP,signal.SIG_IGN)
        pid=os.fork()
        if pid:
            print('四路任务已交给 Hyperstack，PID',pid,'日志',log)
            return
        os.setsid()
        with open(os.devnull) as devnull: os.dup2(devnull.fileno(),0)
        os.dup2(lf.fileno(),1)
        os.dup2(lf.fileno(),2)
    try: work()
    except BaseException:
        traceback.print_exc()
        note('TRANSFER_FAILED，请排查后用 start 续传。')
        os._exit(1)
    os._exit(0)

main()
PY
