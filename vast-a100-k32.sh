#!/usr/bin/env bash
# Run in Windows Git Bash or directly on Hyperstack. No private keys are copied.
set -euo pipefail
umask 077
action=${1:-start}
case "$action" in
    start|status|log) ;;
    *) echo 'Usage: bash vast-a100-k32.sh [start|status|log]' >&2; exit 2 ;;
esac

# Only the control script goes through the PC. The worker lives on Hyperstack.
case "$OSTYPE" in
    msys*|cygwin*|mingw*|darwin*)
        remote_script=vast-a100-65995073-k32.sh
        if [[ $action == start ]]; then
            scp -q "$0" "hyperstack:$remote_script"
        fi
        exec ssh -t hyperstack "bash ~/$remote_script $action"
        ;;
esac

dir=/data/repeat_sft/runs/structure-fps-320x30-s42/k32-m10
remote=root@66.160.146.100
key="$HOME/.ssh/vast_rsync"
log="$HOME/rsync-vast-65995073-k32.log"
fail() { printf '%s\n' "$*" >&2; exit 1; }
exec 9>>"$log.lock"
if [[ $action != start ]]; then
    [[ -f $log ]] || fail "尚未找到日志 $log"
    if [[ $action == log ]]; then
        exec tail -n 12 -f "$log"
    fi
    if flock -n 9; then
        echo "当前没有传输进程，以下是最后一次日志。"
        flock -u 9
    else
        echo "后台任务运行中（包括预检和等待重试）。"
    fi
    tail -c 8192 "$log" | tr '\r' '\n' | tail -n 8
    printf '\n'
    exit 0
fi

flock -n 9 || fail '同一任务已在运行，请用 status 查看进度。'
[[ -r $key ]] || fail "找不到 $key，请在 Hyperstack 或本地 Git Bash 中运行。"
[[ -d $dir ]] || fail "Hyperstack 源目录不存在 $dir"
[[ -n $(find "$dir/" -type f -print -quit) ]] || fail '源目录没有普通文件，请先检查挂载。'
for tool in ssh rsync nohup nice ionice; do
    command -v "$tool" >/dev/null || fail "Hyperstack 缺少 $tool"
done
bytes=$(du -sb -- "$dir/" | cut -f1)
echo "Hyperstack 源目录 $dir/  ($bytes bytes)"
ssh_opts=(-F /dev/null -a -T -p 51966 -o IdentitiesOnly=yes -o IdentityAgent=none
          -o PreferredAuthentications=publickey -o Compression=no -o ConnectTimeout=30
          -o ServerAliveInterval=20 -o ServerAliveCountMax=5)
# First use is interactive so that OpenSSH can ask for host key verification.
ssh "${ssh_opts[@]}" -i "$key" -o StrictHostKeyChecking=ask "$remote" \
    "bash -s -- '$dir' '$bytes'" <<'VAST'
set -euo pipefail
dest=$1
bytes=$2
id=${CONTAINER_ID:-}
if [[ -z $id && $(hostname) =~ ^[Cc]\.([0-9]+)$ ]]; then id=${BASH_REMATCH[1]}; fi
if [[ -n $id && $id != 65995073 ]]; then
    echo "实例 ID 不匹配，收到 $id，已停止。" >&2
    exit 1
fi
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
echo "Vast ${id:-ID unavailable} / $gpu"
[[ $gpu == *A100* ]] || { echo '目标不是 A100，已停止。' >&2; exit 1; }
if [[ ! -e /data && ! -L /data ]]; then
    mkdir -p /workspace/data
    ln -sT /workspace/data /data
fi
[[ -d /data && -w /data ]] || { echo '/data 有冲突或不可写，原路径未改动。' >&2; exit 1; }
echo "/data -> $(readlink -f /data)"
[[ ! -L "$dest" ]] || { echo "目标 k32-m10 是软链接，停止以免写到其他目录。" >&2; exit 1; }
mkdir -p "$dest"
[[ -w "$dest" ]] || { echo '目标目录无法写入。' >&2; exit 1; }
df -h "$dest"
free=$(df -B1 --output=avail "$dest" | tail -n 1)
existing=$(du -sb -- "$dest/" | cut -f1)
if (( free + existing < bytes )); then
    echo 'A100 的可用空间不足，未开始传输。' >&2
    exit 1
fi
if ! command -v rsync >/dev/null; then
    echo 'A100 缺少 rsync，正在安装。'
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends rsync
fi
command -v rsync
VAST

rsh="ssh ${ssh_opts[*]} -i '$key' -o StrictHostKeyChecking=yes -o BatchMode=yes"
# The lock (fd 9) is inherited by the background shell and released at exit.
nohup nice -n 19 ionice -t -c 3 bash -c '
    for attempt in 1 2 3 4 5 6; do
        printf "\n%s  attempt=%s  k32-m10\n" "$(date -Is)" "$attempt"
        "$@"
        rc=$?
        printf "\nrsync exit=%s\n" "$rc"
        if (( rc == 0 )); then echo "DONE k32-m10"; exit 0; fi
        case "$rc" in
            10|12|30|35|255) ;;
            *) break ;;
        esac
        if (( attempt < 6 )); then echo "Retry in 30s"; sleep 30; fi
    done
    echo "FAILED k32-m10  exit=$rc"
    exit "$rc"
' worker rsync -ah --no-owner --no-group --no-devices --no-specials \
    --partial-dir=.rsync-partial --timeout=300 --no-inc-recursive \
    --outbuf=L --info=progress2 --stats -e "$rsh" -- "$dir/" "$remote:$dir/" \
    < /dev/null > "$log" 2>&1 &
pid=$!
disown "$pid" 2>/dev/null || true
printf '后台任务已提交，Hyperstack PID=%s\n日志 %s\n' "$pid" "$log"
sleep 1
tail -c 1536 "$log" | tr '\r' '\n' | tail -n 5
printf '\n'
