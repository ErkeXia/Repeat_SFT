#!/usr/bin/env bash
# Run once in Windows Git Bash: bash ~/Downloads/vast-speed.sh
# The laptop only starts the test. Payload: Hyperstack -> Vast, over direct SSH.
# Need OpenSSH 8.9+ on the laptop and source, already-trusted hosts, and Python 3
# on the Linux servers. No package installation, firewall or SSH config changes.
set -euo pipefail
umask 077
fail() { printf '停止：%s\n' "$*" >&2; exit 1; }

src=hyperstack
dst=vast5090
cfg="$HOME/.ssh/config"
known="$HOME/.ssh/known_hosts"
for c in ssh ssh-keygen ssh-agent ssh-add base64 awk mktemp; do
    command -v "$c" >/dev/null || fail "缺少 $c，请在 Windows 本地 Git Bash 运行。"
done
[[ -r "$cfg" && -r "$known" ]] || fail "请从已有 SSH 配置的 Windows 本地 Git Bash 运行，并先确认你能分别登录 hyperstack 和 vast5090。"
work=$(mktemp -d)
unset SSH_AUTH_SOCK SSH_AGENT_PID
cleanup() {
    if [[ -n "${SSH_AGENT_PID:-}" ]]; then ssh-agent -k >/dev/null 2>&1 || true; fi
    rm -f "$work/src" "$work/dst" "$work/hosts" "$work/destkey"
    rmdir "$work" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

# Read effective client settings. No private key data is placed in this folder.
ssh -G -T -F "$cfg" "$src" > "$work/src"
ssh -G -T -F "$cfg" "$dst" > "$work/dst"
field() { awk -v k="$2" '$1==k {sub(/^[^ ]+ +/,""); print; exit}' "$1"; }
host=$(field "$work/dst" hostname)
port=$(field "$work/dst" port)
user=$(field "$work/dst" user)
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9._:-]*$ && "$port" =~ ^[0-9]+$ && "$user" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_-]*$ ]] || fail '请检查 vast5090 的 HostName、Port、User。'
case "$host" in
    vast5090|ssh*.vast.ai|proxy*.vast.ai|localhost|127.0.0.1) fail "请将 vast5090 指向 Vast 的 Direct SSH 地址和端口。" ;;
esac
[[ $(field "$work/src" hostname) != hyperstack ]] || fail '找不到 hyperstack 的 SSH 配置。'
key=$(field "$work/dst" identityfile)
key=${key#\"}; key=${key%\"}
case "$key" in '~/'*) key="$HOME/${key:2}" ;; esac
[[ -f "$key" ]] || fail '找不到 vast5090 的 IdentityFile。请检查本地 SSH 配置里指定的私钥路径。'

# Pin the two host identities using the laptop's existing known_hosts records.
extract_host() {
    local h p label
    h=$(field "$1" hostname)
    p=$(field "$1" port)
    label="$h"
    if [[ "$p" != 22 ]]; then label="[$h]:$p"; fi
    ssh-keygen -F "$label" -f "$known" |
        awk -v alias_name="$2" '$1!~/^[@#]/ && $2~/^(ssh-ed25519|ecdsa-sha2-nistp[0-9]+|ssh-rsa)$/ {print alias_name,$2,$3; ok=1} END {if (!ok) exit 1}' ||
        fail "没有找到 $3 的主机公钥。请先用 ssh $3 核实主机指纹后登录一次。"
}
extract_host "$work/src" bench-source "$src" > "$work/hosts"
extract_host "$work/dst" bench-vast "$dst" > "$work/destkey"
cat "$work/destkey" >> "$work/hosts"
pin=$(base64 < "$work/destkey" | tr -d '\r\n')

# The separate, short-lived agent permits only the two specified SSH hops.
# It is never forwarded on to Vast. Do not fall back to an unrestricted agent.
printf '%s\n' '正在本机启动临时 SSH 代理，密钥授权最长 120 秒。'
agent_setup=$(ssh-agent -s) || fail "本机无法启动临时 ssh-agent，请使用 Windows Git Bash。"
eval "$agent_setup" >/dev/null
ssh-add -q -t 120 -H "$work/hosts" -h bench-source -h "bench-source>$user@bench-vast" "$key" ||
    fail '无法加载受限密钥。请使用新版 Git for Windows 自带的 OpenSSH，并检查私钥口令。'
printf '%s\n' 'Hyperstack → Vast 直连测速，最多 128 MiB，接收端不保存测试数据。'
ssh -F "$cfg" -T -A -o IdentityAgent=SSH_AUTH_SOCK -o ControlMaster=no -o ControlPath=none -o ClearAllForwardings=yes \
    -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o HostKeyAlias=bench-source \
    -o "UserKnownHostsFile=$work/hosts" -o ConnectTimeout=20 \
    -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
    "$src" "python3 - '$host' '$port' '$user' '$pin'" <<'HYPERSTACK'
import base64, os, pathlib, shlex, subprocess, sys, tempfile
host, port, user, pinned = sys.argv[1:]
if not os.environ.get('SSH_AUTH_SOCK'):
    sys.exit("Hyperstack 未收到受限 SSH 代理，请检查是否允许 agent forwarding。")
# This small program runs on Vast. Start the clock on arrival, not at login.
receiver = r"""
import os, select, time
first = os.read(0, 16384)
if not first:
    raise SystemExit('No payload received')
start = time.monotonic()
total = len(first)
while total < 128 * 1024**2:
    remaining = 20 - (time.monotonic() - start)
    if remaining <= 0 or not select.select([0], [], [], remaining)[0]:
        break
    data = os.read(0, 256 * 1024)
    if not data:
        break
    total += len(data)
elapsed = time.monotonic() - start
print('VAST_RESULT', total, len(first), elapsed, flush=True)
"""
with tempfile.TemporaryDirectory(prefix="vast-speed-") as tmp:
    hosts = pathlib.Path(tmp, "known_hosts")
    hosts.write_bytes(base64.b64decode(pinned, validate=True))
    cmd = ["ssh", "-T", "-a", "-F", "/dev/null", "-p", port,
           "-o", "Compression=no", "-o", "BatchMode=yes", "-o", "IdentityFile=none",
           "-o", "HostKeyAlias=bench-vast", "-o", "StrictHostKeyChecking=yes",
           "-o", "UserKnownHostsFile=" + str(hosts), "-o", "UpdateHostKeys=no",
           "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10",
           "-o", "ServerAliveCountMax=2", user + "@" + host,
           "python3 -c " + shlex.quote(receiver)]
    print("已登录 Hyperstack，正在连接 Vast 并发送测试数据。", flush=True)
    try:
        with subprocess.Popen(["head", "-c", "134217728", "/dev/zero"], stdout=subprocess.PIPE) as gen:
            try:
                run = subprocess.run(cmd, stdin=gen.stdout, stdout=subprocess.PIPE, timeout=60)
            finally:
                gen.stdout.close()
    except subprocess.TimeoutExpired:
        sys.exit("Hyperstack 到 Vast 的 SSH 超时。请检查 Vast Direct SSH 的外部端口和来源 IP 限制。")
rows = [s.split() for s in run.stdout.splitlines() if s.startswith(b'VAST_RESULT ')]
if run.returncode != 0 or not rows:
    sys.exit("未取得测速结果。请查看上面的 SSH 提示，检查 Vast 的地址、公钥、远程 Python 3 和代理转发。")
_, n, first, sec = rows[-1]
n, first, sec = int(n), int(first), float(sec)
if not first < n <= 128 * 1024**2 or not 0 < sec < 120:
    sys.exit("收到的数据不足，无法可靠测量。")
speed = (n - first) / sec
print(f"\n实测 Hyperstack → Vast   {speed/1e6:.2f} MB/s   {speed/2**20:.2f} MiB/s   {speed*8/1e6:.1f} Mbps")
print(f"共接收 {n/2**20:.2f} MiB，计时 {sec:.2f} 秒（不含 SSH 登录时间）。")
def eta(size):
    s = round(size / speed)
    return f"{s//3600:02d}:{s//60%60:02d}:{s%60:02d}"
print("按此速度，10 GB 约需 " + eta(10**10) + "（时:分:秒）。")
base = pathlib.Path('/data/repeat_sft/runs/structure-fps-320x30-s42')
sizes = []
for name in ('k04-m80', 'k08-m40', 'k16-m20'):
    path = base / name
    if not path.is_dir():
        continue
    try:
        size = int(subprocess.check_output(['du','-sb','--',str(path)], timeout=10).split()[0])
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        continue
    sizes.append(size)
    print(f"{name}   {size/1e9:.2f} GB   预计 {eta(size)}")
if len(sizes) == 3:
    print(f"三个目录共 {sum(sizes)/1e9:.2f} GB，预计 {eta(sum(sizes))}。")
else:
    print("未读到全部三个目录的大小，省略合计。")
print("实际 rsync 还受小文件数量、磁盘、已传文件和网络波动影响。")
HYPERSTACK

