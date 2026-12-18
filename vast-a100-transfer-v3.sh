#!/usr/bin/env bash
# From Windows Git Bash. The data stream goes directly between the two machines.
# No installs, configuration edits, private key uploads or persistent SSH grants.
set -euo pipefail
umask 077
export MSYS_NO_PATHCONV=1
mode=${1:-check}
src=66.160.146.100
sp=51966
dst=154.64.231.142
dp=31501
# Destination ED25519 identity observed in the successful login.
dst_fingerprint='SHA256:Yvt6BuRvUDxhQ14hKMT2Qm8tMg+VfRYFssIqoOcPmpw'

key=${KEY:-$HOME/.ssh/multimodal-key_Hyperstack.pem}
known="$HOME/.ssh/known_hosts"
fail() { echo "$*" >&2; exit 1; }
case "$mode" in
check|start|auto|status|verify|_state) ;;
*)
  cat <<'HELP'
Windows Git Bash    bash vast-a100-transfer-v3.sh [check|start|auto|status|verify]
  check   只读预检，列出数据范围、跳过的目录、待传大小、同名文件和可用空间（默认）
  start   旧 A100 后台推送，自动校验。中断后重跑可续传。不会覆盖同名文件。
  auto    在本地监控并接续 v2/v3，最多发起 24 次。已成功时不会开始新任务。
          保持本窗口和网络可用。Ctrl+C 退出监控，已启动的服务器任务继续运行。
  status  查看旧 A100 上的任务和最近日志
  verify  独立重新校验全部源数据，前台执行，保留新机独有文件
范围 /workspace/data/repeat_sft/ 到新机相同路径。请暂停对待传数据的写入。
本地和两端需要 OpenSSH，容器需要 Python 3.8+。只在登录阶段短时转发限目的地代理。
不修改 SSH 配置、authorized_keys、项目或软件环境，不创建 /data 软链接。
HELP
  [[ $mode == -h || $mode == --help || $mode == help ]] && exit 0 || exit 2 ;;
esac
[[ -r $key ]] || fail "找不到本地 PEM 文件 $key"
opts=(-T -F /dev/null -S none -o ClearAllForwardings=yes -o ConnectTimeout=35
      -o ConnectionAttempts=2 -o ServerAliveInterval=20 -o ServerAliveCountMax=6
      -o UpdateHostKeys=no -o Compression=no)
direct() {
    local ip=$1 port=$2
    shift 2
    ssh "${opts[@]}" -a -o IdentitiesOnly=yes -i "$key" -p "$port" "root@$ip" "$@"
}
# Only this controller stays on the PC. No new transfers are launched while
# the worker holds the original v2 lock, or while we cannot read its status.
if [[ $mode == auto ]]; then
    interval=45
    starts=0
    errors=0
    trap 'exit 130' INT HUP TERM
    echo "在本地监控旧 A100。请保持窗口和网络可用，Ctrl+C 仅停止监控。"
    fatal='[Pp]ermission denied|[Hh]ost key verification failed|IDENTIFICATION HAS CHANGED|指纹|身份不符|ID 不符|无法加载|私钥|空间不足|[Nn]o space left|[Dd]isk quota exceeded|冲突|校验失败|源文件发生变化|文件内容不同|目标路径异常'
    transient='[Tt]imed out|[Cc]onnection (reset|refused|closed|to .* closed)|[Bb]roken pipe|[Nn]etwork is unreachable|No route to host|not responding|连接中断|接收端仍忙|已有任务正在运行|[Cc]onnection aborted'
    while true; do
        if info=$(bash "$0" _state 2>&1); then
            errors=0
            state=$(printf '%s\n' "$info" | tr -d '\r' | awk '/^POLL=/{s=$0} END{print s}')
            printf '%s\n' "$info" | sed -n 's/^SHOW=//p'
        else
            printf '%s\n' "$info" >&2
            if grep -Eq "$fatal" <<<"$info" || ! grep -Eq "$transient" <<<"$info"; then
                fail "无法确认源端任务状态，已停止监控，未启动新任务。"
            fi
            errors=$((errors+1))
            (( errors < 8 )) || fail "连续 8 次无法读取状态。网络恢复后请重新运行 auto。"
            echo "暂时无法读取状态，稍后重查。"
            sleep "$interval"
            continue
        fi
        case "$state" in
            POLL=done) echo "已通过校验。"; exit 0 ;;
            POLL=busy) sleep "$interval"; continue ;;
            POLL=empty|POLL=retry) ;;
            *) fail "已停止自动重试。请用 status 查看具体原因，保留两端文件。" ;;
        esac
        (( starts < 24 )) || fail "已达到 24 次启动上限。请用 status 检查两机网络和任务。"
        starts=$((starts+1))
        echo "发起第 $starts/24 次启动，先核对新机已有数据。"
        if launch=$(bash "$0" start 2>&1); then
            printf '%s\n' "$launch" | grep -Ev '^(Welcome to vast.ai|Have fun!|AI agents:)' || :
        else
            printf '%s\n' "$launch" >&2
            if grep -Eq "$fatal" <<<"$launch" || ! grep -Eq "$transient" <<<"$launch"; then
                fail "启动未确认。请运行 status 核对任务，未强制重试。"
            fi
            echo "启动时连接中断或已有任务，稍后重新检查远端锁。"
        fi
        sleep "$interval"
    done
fi
if [[ $mode == status || $mode == _state ]]; then
    direct "$src" "$sp" "python3 -Bu - $mode" <<'PY'
import os, re, socket, fcntl, pathlib, sys
labels=(socket.gethostname(),os.getenv('CONTAINER_ID',''),os.getenv('VAST_CONTAINERLABEL',''))
ids={x.split('.')[-1] for x in labels if re.fullmatch(r'(?:[cC]\.)?[0-9]+',x)}
if ids!={'65995073'}:raise SystemExit('旧实例 ID 不符。')
log=pathlib.Path.home()/'repeat-sft-to-31501.log'
poll=sys.argv[1]=='_state'
if log.is_symlink():raise SystemExit('源端日志路径异常。')
if not log.exists():
    if poll: print('POLL=empty');sys.exit(0)
    raise SystemExit('还没有传输记录。')
if not log.is_file():raise SystemExit('源端日志路径异常。')
with log.open('rb') as f:
    try:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        busy=False
    except BlockingIOError:busy=True
    f.seek(max(0,os.fstat(f.fileno()).st_size-32768))
    tail=f.read().decode(errors='replace').rsplit('\n=== JOB_BEGIN ===\n',1)[-1].strip()
lines=tail.splitlines()
last=lines[-1] if lines else ''
stamp=r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC '
ok=(len(lines)>=2 and re.match(stamp+r'DONE$',last) and re.match(stamp+r'VERIFY_OK ',lines[-2]))
if not poll:
    print('后台运行中' if busy else ('任务成功结束。' if ok else '任务已退出，请检查最后的错误信息。'))
    print('\n'.join(lines[-16:]))
else:
    state='stop'
    if busy:state='busy'
    elif ok:state='done'
    elif re.match(stamp+'FAILED ',last):
        network=r'Broken pipe|Connection (?:to .* closed|closed|reset|aborted|refused)|timed out|not responding|连接中断|接收端仍忙|Network is unreachable|No route to host'
        permanent=r'Permission denied|Host key verification failed|IDENTIFICATION HAS CHANGED|No space left|Disk quota exceeded|Read-only file system|Input/output error|空间不足|指纹|身份不符|校验失败|冲突|源文件发生变化|源文件被截断|同名文件内容不同|路径异常|续传文件异常|非法或排除'
        recent='\n'.join(lines[-7:])
        if not re.search(permanent,recent,re.I) and (
                re.search(network,last,re.I) or ('连接中断' in last and re.search(network,recent,re.I))):
            state='retry'
    for row in lines[-(1 if busy else 2 if ok else 4):]:print('SHOW='+row)
    print('POLL='+state)
PY
    exit
fi
for util in ssh-agent ssh-add ssh-keygen base64; do
    command -v "$util" >/dev/null || fail "请使用 Git Bash，缺少 $util"
done
# First contact happens on the user's PC, with normal host key verification.
probe='import os,re,socket
labels=(socket.gethostname(),os.getenv("CONTAINER_ID",""),os.getenv("VAST_CONTAINERLABEL",""))
ids={x.split(".")[-1] for x in labels if re.fullmatch(r"(?:[cC]\.)?[0-9]+",x)}
if not ids and labels[0]=="7db5bdab1c09":
    ids.add("docker-7db5bdab1c09")
if len(ids)!=1:raise SystemExit("无法识别 Vast 实例或当前容器名不符。")
print("VAST_ID",ids.pop())'
identify() {
    printf '%s\n' "$probe" | direct "$1" "$2" 'python3 -Bu -' | tr -d '\r' | awk '$1=="VAST_ID" {print $2}'
}
echo "旧 A100  $src:$sp"
oldid=$(identify "$src" "$sp")
[[ $oldid == 65995073 ]] || fail "旧实例 ID 不符，未迁移。"
echo "新 A100  $dst:$dp"
newid=$(identify "$dst" "$dp")
[[ ( $newid =~ ^[0-9]+$ || $newid == docker-7db5bdab1c09 ) && $newid != "$oldid" ]] || fail "新实例 ID 异常，未迁移。"
echo "Vast $oldid -> $newid"
if [[ -n ${NEW_ID:-} && $newid != "$NEW_ID" ]]; then fail '新实例 ID 与 NEW_ID 不符。'; fi
work=$(mktemp -d)
unset SSH_AUTH_SOCK SSH_AGENT_PID
cleanup() {
    if [[ -n ${SSH_AGENT_PID:-} ]]; then ssh-agent -k >/dev/null 2>&1 || :; fi
    rm -f "$work/src" "$work/dst" "$work/both"
    rmdir "$work" 2>/dev/null || :
}
trap cleanup EXIT
trap 'exit 130' INT HUP TERM
pin() {
    ssh-keygen -F "[$1]:$2" -f "$known" |
        awk -v name="$3" '$1!~/^[@#]/ && $2~/^(ssh-ed25519|ecdsa-sha2-nistp[0-9]+|ssh-rsa)$/ {print name,$2,$3; ok=1} END{if(!ok)exit 1}'
}
pin "$src" "$sp" sft-source > "$work/src" || fail "未找到旧机的已验证主机指纹。"
pin "$dst" "$dp" sft-destination | awk '$2=="ssh-ed25519"' > "$work/dst" || fail "未找到新机的已验证主机指纹。"
seen_fp=$(ssh-keygen -E sha256 -lf "$work/dst" | awk '{print $2}' | sort -u)
[[ $seen_fp == "$dst_fingerprint" ]] || fail "新机 ED25519 指纹与之前验证的不一致。请核实当前 Vast 地址和主机密钥。"
cat "$work/src" "$work/dst" > "$work/both"
hostkey=$(base64 <"$work/dst" | tr -d '\r\n')
agent_cmd=$(ssh-agent -s) || fail "无法启动临时 SSH 代理，请在本地 Git Bash 中运行。没有向远程复制密钥。"
eval "$agent_cmd" >/dev/null
ssh-add -q -t 180 -H "$work/both" -h sft-source -h 'sft-source>root@sft-destination' "$key" ||
    fail "无法加载限目的地临时 SSH 代理，请使用较新的 Git for Windows 自带 OpenSSH。"
ssh "${opts[@]}" -A -o IdentityAgent=SSH_AUTH_SOCK -o IdentityFile=none \
    -o StrictHostKeyChecking=yes -o HostKeyAlias=sft-source \
    -o "UserKnownHostsFile=$work/both" -p "$sp" "root@$src" \
    "python3 -Bu -c 'import sys;program=sys.stdin.read();exec(compile(program,\"a100-data\",\"exec\"))' send $mode $newid $dst $dp $hostkey" <<'PY'
import os,sys,re,shlex,socket,json,shutil,fcntl,hashlib,fnmatch,time,base64,zlib,stat,tempfile,subprocess as sp
from pathlib import Path as P
from collections import defaultdict
side,mode,newid=sys.argv[1:4]
is_sender=side=="send"
base=P("/workspace/data/repeat_sft")
log=P.home()/"repeat-sft-to-31501.log"
block=1024*1024
os.umask(0o077)
def ensure(ok,msg):
    if not ok:raise RuntimeError(msg)
def gib(n):return f"{n/2**30:.3f} GiB"
def now():return time.strftime("%Y-%m-%d %H:%M:%S UTC",time.gmtime())
def identify():
    labels=(socket.gethostname(),os.getenv("CONTAINER_ID",""),os.getenv("VAST_CONTAINERLABEL",""))
    ids={x.split(".")[-1] for x in labels if re.fullmatch(r"(?:[cC]\.)?[0-9]+",x)}
    if not is_sender and not ids and labels[0]=="7db5bdab1c09":
        ids.add("docker-7db5bdab1c09")
    ensure(ids==({"65995073"} if is_sender else {newid}),f"实例身份不符 {ids}")
    ensure(P("/workspace").is_dir() and not P("/workspace").is_symlink(),"需要标准 /workspace 目录。")
    for d in [base.parent,base]:
        ensure(not d.is_symlink() and (not d.exists() or d.is_dir()),f"路径冲突 {d}")
    if is_sender:ensure(base.is_dir(),f"找不到源目录 {base}")
    if base.is_dir():ensure(not sensitive_dir(base),f"{base} 本身像虚拟环境，请先检查目录。")
def excluded(n):
    name=n.lower()
    if name in (".ssh",".aws",".gnupg",".git",".git-credentials",".netrc",".env",".conda","conda-meta",
        "venv","venvs","env","envs","virtualenv","virtualenvs","__pycache__","site-packages",
        "dist-packages","node_modules",".ipynb_checkpoints",".pytest_cache",".mypy_cache",".rsync-partial",
        "pip-cache","pip_cache","uv_cache","uv-cache","torch_compile_cache","triton_cache","__pypackages__",
        "id_rsa","id_ed25519","credentials.json","token","stored_tokens",".vast_api_key","pyvenv.cfg"):
        return True
    return any(fnmatch.fnmatch(name,pat) for pat in (".venv*","venv-*","venv_*","*.venv",".env.*","*.env",
        "*.env.*","*.key","*.pem","*.p12","*.pfx","*.pyc","*.pyo","*.whl",".a100-part-*"))
def valid(rel):
    t=rel.split("/")
    return len(t)<=120 and all(n not in ("",".","..") and not excluded(n) for n in t)
def sensitive_dir(path):
    return (path/"pyvenv.cfg").is_file() or (path/"conda-meta").is_dir() or (
        (path/"bin"/"activate").is_file() and (path/"bin/python").exists())
def safe_link(rel,t):
    if not t or os.path.isabs(t):return False
    norm=os.path.normpath(os.path.join(os.path.dirname(rel),t))
    return valid(norm) and not norm.startswith("../")
def scan():
    rows=[]; skipped=[]; files=set(); links=[];sizes=defaultdict(int)
    def error(e):raise e
    for root,dirs,names in os.walk(base,onerror=error,followlinks=False):
        dirs.sort()
        for n in list(dirs)+sorted(names):
            p=P(root)/n
            rel=p.relative_to(base).as_posix()
            if excluded(n) or (n in ("pip","uv","torch","triton") and p.parent.name==".cache") or (
                    n in dirs and not p.is_symlink() and sensitive_dir(p)):
                if n in dirs:dirs.remove(n)
                skipped.append(rel);continue
            if p.is_symlink():
                if n in dirs:dirs.remove(n)
                links.append((p,rel,os.readlink(p)));continue
            if p.is_dir():rows.append(["d",rel,0,0]);files.add(rel);continue
            st=p.stat()
            if not stat.S_ISREG(st.st_mode):
                skipped.append(rel);continue
            rows.append(["f",rel,st.st_size,st.st_mtime_ns])
            files.add(rel);sizes[rel.split("/",1)[0]]+=st.st_size
    for p,rel,t in links:
        norm=os.path.normpath(os.path.join(os.path.dirname(rel),t))
        if safe_link(rel,t) and norm in files and p.exists() and base in p.resolve().parents:
            rows.append(["l",rel,t,0])
        else:skipped.append(rel)
    ensure(any(r[0]=="f" for r in rows),"没有可传输的普通文件。")
    for k,n in sorted(sizes.items(),key=lambda x:-x[1])[:25]:print(f"  {k}   {gib(n)}")
    print(f"共 {sum(r[0]=='f' for r in rows)} 个普通文件，{gib(sum(sizes.values()))}。排除 {len(skipped)} 个文件或目录。")
    for name in skipped[:20]:print("SKIP",repr(name))
    return rows
def emit(f,x):
    f.write(json.dumps(x,separators=(",",":"),ensure_ascii=True).encode()+b"\n");f.flush()
def read(f):
    b=f.readline()
    ensure(b,"SSH 连接中断。可再次执行 start 续传。")
    try:obj=json.loads(b)
    except ValueError:raise RuntimeError(f"远端出现非协议输出 {b[:100]!r}")
    if isinstance(obj,dict) and "error" in obj:raise RuntimeError(obj["error"])
    return obj
def temp(p):
    return p.with_name(".a100-part-"+hashlib.sha256(os.fsencode(p.name)).hexdigest())
def hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(block),b""):h.update(b)
    return h.hexdigest()
def unchanged(p,n,ts):
    st=p.lstat()
    ensure(stat.S_ISREG(st.st_mode) and st.st_size==n and st.st_mtime_ns==ts, f"源文件发生变化 {p}")
def receiver():
    fi=sys.stdin.buffer;fo=sys.stdout.buffer
    identify()
    if mode=="start":
        base.mkdir(parents=True,exist_ok=True)
        # Prevent a stale receiver from racing a fresh attempt after a drop.
        lockfd=os.open(base,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:fcntl.flock(lockfd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("接收端仍忙，请稍后重试。")
    emit(fo,{"ready":newid})
    rows=read(fi)
    root=next(p for p in [base,base.parent,base.parent.parent] if p.is_dir())
    available=shutil.disk_usage(root).free
    present=0;need=0;full=0
    missing=[];folders=[];links=[];known={base}
    for i,(kind,rel,val,ts) in enumerate(rows):
        ensure(valid(rel),"非法或排除的目标路径")
        p=base/rel
        ensure(p.parent in known,f"目标父路径异常 {p}")
        if kind=="d":
            ensure(not p.is_symlink() and (not p.exists() or (p.is_dir() and not sensitive_dir(p))),f"目标目录冲突 {p}")
            known.add(p)
            if not p.exists():folders.append(p)
        elif kind=="l":
            ensure(safe_link(rel,val),"跳过不安全软链接")
            if p.is_symlink():ensure(os.readlink(p)==val,f"软链接冲突 {p}")
            elif not p.exists():links.append((p,val))
            else:raise RuntimeError(f"路径已存在 {p}")
        elif kind=="f":
            ensure(not p.is_symlink(),f"目标为软链接 {p}")
            if p.exists():
                ensure(p.is_file(),f"目标不是普通文件 {p}")
                present+=1
            else:
                part=temp(p)
                off=0
                if os.path.lexists(part):
                    st=part.lstat()
                    ensure(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_size<=val,f"续传文件异常 {part}")
                    off=st.st_size
                missing.append([i,off]);need+=val-off;full+=val
        else:raise RuntimeError("未知项目")
    alias=P("/data")
    same=alias.is_dir() and alias.resolve()==base.parent.resolve()
    emit(fo,{"missing":missing,"bytes":need,"full":full,"present":present,"free":available,
             "alias":same,"dirs":len(folders),"links":len(links)})
    if mode=="check":return
    if mode=="verify":
        ensure(not missing and not folders and not links,"新机仍缺少文件、目录或软链接。")
    else:
        ensure(available>=need,"可用空间不足。")
        base.mkdir(parents=True,exist_ok=True)
        for p in folders:p.mkdir(exist_ok=True)
        for idx,off in missing:
            _,rel,size,ts=rows[idx]
            p=base/rel;part=temp(p)
            h=hashlib.sha256()
            if off:
                with part.open("rb") as f:
                    for b in iter(lambda:f.read(block),b""):h.update(b)
                emit(fo,h.hexdigest())
                reuse=read(fi)
                if not reuse:
                    h=hashlib.sha256();off=0
            flags=os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW|(os.O_APPEND if off else os.O_TRUNC)
            with os.fdopen(os.open(part,flags,0o600),"ab" if off else "wb") as out:
                left=size-off
                while left:
                    buf=fi.read(min(block,left))
                    ensure(buf,"连接中断，已保留续传文件。")
                    out.write(buf);h.update(buf);left-=len(buf)
            expected=read(fi)
            ensure(h.hexdigest()==expected and part.stat().st_size==size,f"传输校验失败 {rel}")
            os.utime(part,ns=(ts,ts))
            os.link(part,p,follow_symlinks=False)
            part.unlink()
        for p,t in links:p.symlink_to(t)
    emit(fo,"HASH")
    expected=read(fi)
    bad=[]
    for idx,sha in expected:
        p=base/rows[idx][1]
        if p.is_symlink() or not p.is_file() or hash_file(p)!=sha:bad.append(rows[idx][1])
    emit(fo,{"bad":bad,"free":shutil.disk_usage(base).free})

def sender(proc,rows,notify):
    fi=proc.stdout;fo=proc.stdin
    ensure(read(fi)=={"ready":newid},"接收端身份校验失败。")
    emit(fo,rows)
    plan=read(fi)
    missing=plan["missing"]
    print(f"新机剩余 {gib(plan['free'])}，已存在 {plan['present']} 个文件，需补传 {len(missing)} 个，预计 {gib(plan['bytes'])}。")
    partial=sum(off for _,off in missing)
    if partial:print("检测到部分文件",gib(partial),"，将逐个校验已传部分。")
    print("预计传完剩余",gib(plan["free"]-plan["bytes"]))
    if not plan["alias"]:print("注意，新机 /data 未指向 /workspace/data。将使用实际路径，不改动软链接。")
    if mode!="verify":ensure(plan["free"]>=plan["bytes"],"目标空间不足。")
    if mode=="check":
        print("CHECK_OK   预检只按路径估算，start 会校验实际内容。");return
    if mode=="verify" and (missing or plan["dirs"] or plan["links"]):
        raise RuntimeError("新机仍缺少文件、目录或软链接。")
    if notify is not None:
        os.write(notify,b"STARTED\n");os.close(notify)
    hashes={};sent=0;t0=last=time.monotonic()
    for j,(idx,off) in enumerate(missing,1):
        _,rel,size,ts=rows[idx];p=base/rel
        unchanged(p,size,ts)
        h=hashlib.sha256()
        with p.open("rb") as f:
            if off:
                remote_hash=read(fi)
                left=off
                while left:
                    b=f.read(min(left,block));ensure(b,"源文件被截断");h.update(b);left-=len(b)
                ok=h.hexdigest()==remote_hash;emit(fo,ok)
                if ok:
                    print(now(),"RESUME",repr(rel),"已校验并复用",off,"字节。")
                else:
                    print(now(),"RESTART_FILE",repr(rel),"部分内容不匹配，仅重传此文件。")
                    ensure(plan["free"]>=plan["bytes"]+off,"目标空间不足。")
                    plan["bytes"]+=off;f.seek(0);h=hashlib.sha256()
            left=size-f.tell()
            while left:
                b=f.read(min(block,left));ensure(b,"源文件被截断")
                fo.write(b);h.update(b);left-=len(b);sent+=len(b)
                now_t=time.monotonic()
                if now_t-last>=10:
                    print(f"{now()}   {sent/max(1,plan['bytes']):.1%}   {gib(sent)} / {gib(plan['bytes'])}   {sent/2**20/max(0.01,now_t-t0):.2f} MiB/s   {j}/{len(missing)}")
                    last=now_t
        unchanged(p,size,ts)
        hashes[idx]=h.hexdigest()
        emit(fo,hashes[idx])
    ensure(read(fi)=="HASH","目标未确认传输。")
    print(now(),"本次发送",gib(sent),"。正在执行 SHA-256 校验，包括已存在文件。")
    for idx,(kind,rel,n,ts) in enumerate(rows):
        if kind!="f":continue
        p=base/rel
        if idx not in hashes:hashes[idx]=hash_file(p)
        unchanged(p,n,ts)
    emit(fo,list(hashes.items()))
    result=read(fi)
    for name in result["bad"][:30]:print("DIFF",repr(name))
    ensure(not result["bad"],f"{len(result['bad'])} 个同名文件内容不同，未覆盖。")
    for kind,rel,n,ts in rows:
        if kind=="f":unchanged(base/rel,n,ts)
    print(now(),"VERIFY_OK",len(hashes),"个文件一致，新机剩余",gib(result["free"]))

def run(notify=None):
    identify()
    ensure(os.environ.get("SSH_AUTH_SOCK"),"旧机没有收到 SSH 代理。请检查该实例是否允许转发。")
    ip,port,key=sys.argv[4:7]
    print(now(),mode,"65995073 ->",newid,base)
    with tempfile.TemporaryDirectory(prefix="sft-send-") as tmp:
        trust=P(tmp)/"host"
        trust.write_bytes(base64.b64decode(key))
        code=base64.b64encode(zlib.compress(program.encode())).decode()
        loader=f'import base64,zlib;exec(zlib.decompress(base64.b64decode("{code}")))'
        cmd=["ssh","-a","-T","-F","/dev/null","-S","none","-p",port,"-o","HostKeyAlias=sft-destination",
             "-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile="+str(trust),"-o","IdentityFile=none",
             "-o","BatchMode=yes","-o","ConnectTimeout=35","-o","ServerAliveInterval=20","-o","ServerAliveCountMax=6",
             "-o","Compression=no","root@"+ip,"python3 -Bu -c "+shlex.quote(loader)+" recv "+mode+" "+newid]
        with sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE) as proc:
            try:sender(proc,scan(),notify)
            finally:
                try:proc.stdin.close()
                except BrokenPipeError:pass
                try:proc.wait(15)
                except sp.TimeoutExpired:proc.terminate()
            ensure(proc.returncode==0,"接收端退出异常。")
    if mode=="start":print(now(),"DONE")
def background():
    fd=os.open(log,os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("已有任务正在运行，请执行 status。")
    rd,wr=os.pipe()
    pid=os.fork()
    if not pid:
        os.close(rd);os.setsid();os.lseek(fd,0,os.SEEK_END)
        os.dup2(os.open(os.devnull,os.O_RDONLY),0);os.dup2(fd,1);os.dup2(fd,2)
        print("\n=== JOB_BEGIN ===")
        try:run(wr)
        except BaseException as e:
            print(now(),"FAILED",str(e));os._exit(1)
        os._exit(0)
    os.close(fd);os.close(wr)
    msg=os.read(rd,128);os.close(rd)
    with log.open("rb") as f:
        f.seek(max(0,os.fstat(f.fileno()).st_size-4000))
        print(f.read().decode(errors="replace").rsplit("\n=== JOB_BEGIN ===\n",1)[-1][-2400:].strip())
    ensure(msg==b"STARTED\n","未能启动。检查以上 SSH 或路径提示。")
    print("STARTED   旧 A100 后台 PID",pid,"   日志",log)
try:
    if not is_sender:receiver()
    elif mode=="start":background()
    else:run()
except BaseException as e:
    if not is_sender:
        try:emit(sys.stdout.buffer,{"error":str(e)})
        except BaseException:pass
    print("FAILED",str(e),file=sys.stderr);sys.exit(1)
PY
