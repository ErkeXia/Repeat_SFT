#!/usr/bin/env bash
# Vast 65846700 · 从 Windows Git Bash 启动，或在 Hyperstack 的 ubuntu 账号下直接运行。
# start（默认）仅传 k16-m20、k32-m10。status 查传输，vllm 配推理环境，env-status 查安装。
# 首次连接和主机指纹核验需已在 Hyperstack 完成。私钥留在原主机上。
set -euo pipefail
action=${1:-start}
case "$action" in
  start|status|vllm|env-status) ;;
  *) echo '用法: bash vast-65846700.sh [start|status|vllm|env-status]' >&2; exit 2 ;;
esac

base=/data/repeat_sft/runs/structure-fps-320x30-s42
key=$HOME/.ssh/vast_rsync
# 本地只提交本脚本，实际的 rsync 和重试均在 Hyperstack 上执行。
if [[ ${2:-} != --sender && ( $OSTYPE == msys* || $OSTYPE == cygwin* || ( ! -d "$base" && ! -f "$key" ) ) ]]; then
  exec ssh -T -o ForwardAgent=no -o ClearAllForwardings=yes -o RemoteCommand=none \
    -o ConnectTimeout=45 hyperstack "bash -s -- $action --sender" < "$0"
fi
log=$HOME/rsync-vast-65846700-k16-k32.log
if [[ $action == status ]]; then
  [[ -f $log ]] || { echo "还没有传输日志 $log"; exit 1; }
  echo "$log"
  tail -c 8192 "$log" | tr '\r' '\n' | sed '/^[[:space:]]*$/d' | tail -n 9
  if flock -n "$log.lock" true; then echo '传输进程已退出，请检查末尾的结果。'; else echo '传输任务仍在运行。'; fi
  exit
fi
[[ -r $key ]] || { echo "Hyperstack 缺少 $key" >&2; exit 1; }
dest=root@191.44.123.3
conn=(ssh -T -p 31249 -i "$key" -o IdentitiesOnly=yes -o IdentityAgent=none
      -o ForwardAgent=no -o BatchMode=yes -o StrictHostKeyChecking=yes
      -o ConnectTimeout=30 -o Compression=no -o ServerAliveInterval=20 -o ServerAliveCountMax=6)

# 核对实例。安装或创建目录的操作只发生在目标容器上。
prepare_destination() {
  "${conn[@]}" "$dest" "bash -s -- $action" <<'VAST'
set -euo pipefail
actual=${CONTAINER_ID:-${VAST_CONTAINERLABEL:-$(hostname)}}
case "$actual" in
  65846700|C.65846700) ;;
  *) echo "目标返回 $actual，与 Vast 65846700 不符，已停止。" >&2; exit 1 ;;
esac
if [[ $1 == start ]]; then
  if ! command -v rsync >/dev/null; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync
  fi
  mkdir -p /data/repeat_sft/{artifacts,logs,runs/structure-fps-320x30-s42}
  test -w /data/repeat_sft/runs/structure-fps-320x30-s42
  df -h /data
  exit 0
fi

elog=/workspace/repeat-vllm-65846700.log
if [[ $1 == env-status ]]; then
  [[ -f $elog ]] || { echo "还没有环境安装日志 $elog"; exit 1; }
  tail -c 4096 "$elog" | tr '\r' '\n' | sed '/^[[:space:]]*$/d' | tail -n 14
  if flock -n "$elog.lock" true; then echo '安装进程已退出，请检查末尾的结果。'; else echo '环境仍在安装。'; fi
  exit
fi

# 单独安装推理环境。不会在原有 Python 环境里替换 PyTorch 或安装 GPU 驱动。
install_vllm() {
  set -euo pipefail
  trap 'printf "\nsetup exit=%d\n" "$?"' EXIT
  date -u
  cd /workspace
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  local v=/workspace/venvs/repeat-vllm
  local toolsdir=/workspace/venvs/repeat-uv
  mkdir -p /workspace/venvs
  export PATH="$toolsdir/bin:/venv/main/bin:$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null; then
    python3 -m pip install --disable-pip-version-check --no-cache-dir --target "$toolsdir" uv
  fi
  if [[ ! -x $v/bin/python ]]; then uv venv --python 3.12 --seed "$v"; fi
  uv pip install --python "$v/bin/python" vllm --torch-backend=auto
  "$v/bin/python" - <<'GPU'
import torch, vllm
print("torch", torch.__version__, "CUDA", torch.version.cuda, "vLLM", vllm.__version__)
print(torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
x = torch.ones((128, 128), dtype=torch.bfloat16, device="cuda")
if (x @ x)[0, 0].item() != 128:
    raise RuntimeError("BF16 check failed")
print("VLLM_IMPORT_AND_GPU_OK")
GPU
  uv pip freeze --python "$v/bin/python" > "$v/installed.txt"
}
exec 8>>"$elog.lock"
flock -n 8 || { echo '安装任务已在运行。'; exit 0; }
nohup bash -c "$(declare -f install_vllm); install_vllm" >"$elog" 2>&1 </dev/null &
echo "Vast 环境安装已提交，PID=$!，日志 $elog"
VAST
}

if [[ $action != start ]]; then prepare_destination; exit; fi
cd "$base"
for run in k16-m20 k32-m10; do
  [[ -d $run && ! -L $run ]] || { echo "请检查源目录 $base/$run" >&2; exit 1; }
done
for cmd in rsync flock nohup nice; do command -v "$cmd" >/dev/null || { echo "Hyperstack 缺少 $cmd"; exit 1; }; done
exec 9>>"$log.lock"
flock -n 9 || { echo "本轮传输已在运行，日志 $log"; exit 0; }
du -sh --apparent-size k16-m20 k32-m10
prepare_destination 9>&-
# 降低 Hyperstack 上的 CPU 和磁盘调度优先级。网络不设固定上限。
transfer() {
  set -euo pipefail
  trap 'printf "\ntransfer exit=%d\n" "$?"' EXIT
  local transport=$1 target=$2 rc=1 attempt changes
  local opts=(-e "$transport" --partial-dir=.rsync-partial --timeout=300)
  local paths=(k16-m20 k32-m10 "$target")
  for attempt in 1 2 3 4; do
    printf '\n%s  attempt=%s  %s\n' "$(date -u)" "$attempt" "$target"
    if rsync -ah --no-owner --no-group --no-inc-recursive --outbuf=L --info=progress2 \
         "${opts[@]}" "${paths[@]}"; then
      rc=0
      break
    else
      rc=$?
    fi
    printf '\nrsync exit=%s\n' "$rc"
    case $rc in 10|12|30|35|255) ;; *) exit "$rc" ;; esac
    if (( attempt < 4 )); then sleep 30; fi
  done
  (( rc == 0 )) || exit "$rc"
  # 轻量复查文件大小、修改时间和符号链接。不会删除目标端独有的文件。
  changes=$(rsync -rltn --omit-dir-times --itemize-changes "${opts[@]}" "${paths[@]}")
  if [[ -n $changes ]]; then
    printf '\n仍有未同步的项目，请待源文件稳定后再运行。\n%s\n' "$changes"
    exit 1
  fi
  echo 'TRANSFER_OK k16-m20 k32-m10'
}
low=(nice -n 19)
if command -v ionice >/dev/null; then low+=(ionice -t -c 3); fi
nohup "${low[@]}" bash -c "$(declare -f transfer); transfer \"\$@\"" _ \
  "${conn[*]}" "$dest:$base/" >"$log" 2>&1 </dev/null &
echo "Hyperstack 已提交传输，PID=$!，日志 $log"
