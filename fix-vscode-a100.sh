#!/usr/bin/env bash
# Local terminal: Git Bash on Windows. The remote is Ubuntu x86_64.
# check reads status. install uses remote curl. upload uses local curl and SSH.
# The SSH alias is the only connection information used. No credentials here.
set -euo pipefail
umask 077
host=vast-a100-200G
commit=5333c1dd678257d8b3d71cbd683e0923ad2d3d0d
mode=${1:-check}
case "$mode" in
  check|install|upload|cancel-wget) ;;
  *) echo "bash fix-vscode-a100.sh check | install | upload | cancel-wget"; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then echo "一次只能指定一种模式。"; exit 2; fi
url="https://update.code.visualstudio.com/commit:$commit/server-linux-x64/stable"
conn=(ssh -T -a -o ConnectTimeout=20 -o ServerAliveInterval=20 -o ServerAliveCountMax=6
      -o StrictHostKeyChecking=yes -o ClearAllForwardings=yes -o Compression=no "$host")
archive=""
digest=-
if [[ $mode == upload ]]; then
    archive=$(mktemp)
    trap 'rm -f -- "$archive"' EXIT
    echo "在本机下载同一版本的官方安装包，随后通过 SSH 上传。"
    curl -q -fL --proto '=https' --proto-redir '=https' --connect-timeout 15 \
      --max-time 900 --speed-limit 8192 --speed-time 45 --progress-bar "$url" >"$archive"
    gzip -t "$archive"
    digest=$(sha256sum <"$archive" | cut -d' ' -f1)
    [[ $digest =~ ^[0-9a-f]{64}$ ]] || exit 1
    echo "本机已下载 $(wc -c <"$archive") 字节。正在上传。"
fi
# A length-delimited Python program followed, for upload only, by the archive.
# This keeps the binary stream out of Windows shell quoting and does not use scp.
program=$(cat <<'REMOTE_PY'
import os, sys, json, tempfile, hashlib, shutil, time, subprocess, fcntl, platform
from pathlib import Path
mode, version, digest = sys.argv[1:]
base=Path.home()/".vscode-server"/"bin"
dst=base/version
archive=dst/"vscode-server.tar.gz"
url=f"https://update.code.visualstudio.com/commit:{version}/server-linux-x64/stable"
def stop(msg):
    raise SystemExit(msg)
def size():
    try: return archive.stat().st_size
    except FileNotFoundError: return None
def ready(d):
    if not (os.access(d/"node",os.X_OK) and os.access(d/"bin/code-server",os.X_OK)
            and (d/"out/server-main.js").is_file() and (d/"product.json").is_file()):
        return False
    try: return json.loads((d/"product.json").read_text()).get("commit")==version
    except (ValueError,OSError): return False
def active():
    result=[]
    for p in Path("/proc").glob("[0-9]*"):
        if p.name==str(os.getpid()): continue
        try:
            name=(p/"comm").read_text().strip()
            cwd=os.readlink(p/"cwd")
            in_dir=cwd==str(dst) or cwd.startswith(str(dst)+"/")
            if in_dir or name in ("wget","curl","tar","node","code-server","scp"):
                args=(p/"cmdline").read_bytes()
                if in_dir or os.fsencode(dst) in args or url.encode() in args:
                    result.append((p.name,name))
        except (FileNotFoundError,ProcessLookupError,PermissionError): continue
    return result
def idle():
    procs=active()
    if procs:
        stop(f"BUSY 该版本目录仍在使用 {procs}。请取消正在重试的 VS Code 连接，等安装进程退出后再试。未替换原目录。")
def cancel_wget():
    # Opt in only. Never use a process-name-wide kill or an unbound/recycled PID.
    import signal
    if not hasattr(os,"pidfd_open") or not hasattr(signal,"pidfd_send_signal"):
        stop("系统无法安全锁定进程，未发送任何信号。")
    def match(pid):
        d=Path("/proc")/str(pid)
        try:
            args=(d/"cmdline").read_bytes().split(b"\0")
            return (os.readlink(d/"cwd")==str(dst)
                    and os.path.samefile(d/"exe","/usr/bin/wget")
                    and url.encode() in args and b"-O" in args
                    and args[args.index(b"-O")+1] in (b"vscode-server.tar.gz",os.fsencode(archive)))
        except (OSError,IndexError): return False
    found=[int(pid) for pid,name in active() if name=="wget" and match(pid)]
    if len(found)!=1: stop("未找到唯一匹配此版本的 wget，未发送任何信号。")
    pid=found[0]
    fd=os.pidfd_open(pid)
    try:
        if not match(pid): stop("下载进程已变化，未发送任何信号。")
        print("只取消该版本的 wget，PID",pid)
        signal.pidfd_send_signal(fd,signal.SIGTERM)
    finally: os.close(fd)
    print("已请求取消下载。请等待原安装任务退出，再执行 install。")
def status():
    print("检查",dst)
    first=size()
    print("当前安装包字节数",first if first is not None else "未找到")
    print("占用该版本目录的进程",active())
    if ready(dst):
        print("SERVER_FILES_OK 当前版本的核心文件已就绪。")
    else:
        for _ in range(2):
            time.sleep(10)
            current=size()
            print("当前安装包字节数",current if current is not None else "未找到",
                  "较上次变化",current-first if None not in (current,first) else "未知")
            first=current
            if ready(dst):
                print("SERVER_FILES_OK 安装包已解压。")
                break
    if dst.is_dir():
        print("该目录下的锁文件",[p.name for p in dst.glob("vscode-remote-lock*")])
    print("当前剩余空间 %.1f GiB"%(shutil.disk_usage(Path.home()).free/2**30))
def main():
    if mode=="check": return status()
    if platform.system()!="Linux" or platform.machine()!="x86_64":
        stop("需要 Linux x86_64，已退出。")
    if any(p.is_symlink() for p in [base.parent,base,dst]) or (dst.exists() and not dst.is_dir()):
        stop("目标目录类型异常，已退出。")
    if mode=="cancel-wget": return cancel_wget()
    if shutil.disk_usage(Path.home()).free<2**30: stop("可用空间小于 1 GiB，请先检查。")
    base.mkdir(exist_ok=True,parents=True)
    fd=os.open(base,os.O_RDONLY|os.O_DIRECTORY)
    try: fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: stop("另一个修复任务正在运行。")
    idle()
    if ready(dst) and not list(dst.glob("vscode-remote-lock*")):
        if mode=="upload":
            while sys.stdin.buffer.read(1024*1024): pass
        print("SERVER_FILES_OK 核心文件已在，请重连。")
        return
    with tempfile.TemporaryDirectory(dir=base,prefix=".repair-") as tmp:
        tmp=Path(tmp)
        pkg=tmp/"server.tar.gz"
        candidate=tmp/"candidate"
        candidate.mkdir()
        if mode=="upload":
            h=hashlib.sha256()
            with pkg.open("xb") as f:
                for chunk in iter(lambda:sys.stdin.buffer.read(1024*1024),b""):
                    h.update(chunk)
                    f.write(chunk)
            if digest!=h.hexdigest(): stop("上传校验未通过，原安装保持不变。")
        else:
            print("在远端用 curl IPv4 下载微软官方安装包。")
            try:
                subprocess.run(["curl","-q","-4","-fL","--proto","=https","--proto-redir","=https",
                    "--connect-timeout","15","--max-time","900","--speed-limit","8192",
                    "--speed-time","45","--progress-bar","-o",str(pkg),url],check=True)
            except (subprocess.CalledProcessError,FileNotFoundError):
                stop("远端下载失败，未替换原目录。可以在本机执行 bash fix-vscode-a100.sh upload")
        print("已接收",pkg.stat().st_size,"字节，正在检查并解压。")
        subprocess.run(["tar","-xzf",str(pkg),"--strip-components=1","--no-same-owner",
            "--no-same-permissions","-C",str(candidate)],check=True)
        if not ready(candidate): stop("安装包版本或关键文件检查未通过，原目录未改动。")
        subprocess.run([str(candidate/"node"),"--version"],check=True,timeout=15)
        idle()
        backup=None
        if dst.exists():
            backup=base/(".backup-"+version+"-"+str(time.time_ns()))
            dst.rename(backup)
            print("原目录已备份到",backup)
        try:
            candidate.rename(dst)
        except BaseException:
            if backup and not dst.exists(): backup.rename(dst)
            raise
        print("INSTALL_OK",dst)
        print("现在请用 Remote-SSH 重新连接 vast-a100-200G，保持 useExecServer=false。")
main()
REMOTE_PY
)
nbytes=$(printf '%s' "$program" | LC_ALL=C wc -c | tr -d '[:space:]')
{
    printf '%s' "$program"
    if [[ $mode == upload ]]; then cat -- "$archive"; fi
} | MSYS_NO_PATHCONV=1 "${conn[@]}" \
    "python3 -Bu -c 'import sys; data=sys.stdin.buffer.read($nbytes); assert len(data)==$nbytes; exec(compile(data,\"vscode-repair\",\"exec\"))' $mode $commit $digest"
