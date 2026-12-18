#!/usr/bin/env bash
# Run from Windows Git Bash. No Vast API key needed. Transfers use Vast's Copy UI.
# OLD_SSH=<alias> overrides the previous Direct SSH. NEW_SSH defaults to vast-a100-200.
# Optional before prepare: OLD_PY=/.../bin/python OLD_PROJECT=/.../Repeat_SFT
# Optional EXTRA_DIRS=/workspace/models:/workspace/scripts includes separate user directories.
# Optional for smoke: MODEL=/.../model or MODEL=Qwen/Qwen3-4B-Base
set -euo pipefail
export MSYS_NO_PATHCONV=1
old=65995073
mode=${1:-help}
opts=(-T -a -o ClearAllForwardings=yes -o RemoteCommand=none -o ConnectTimeout=40
      -o ConnectionAttempts=2 -o ServerAliveInterval=20 -o ServerAliveCountMax=5)
case "$mode" in
    inspect|prepare)
        id=$old
        if [[ -n ${OLD_SSH:-} ]]; then host=$OLD_SSH
        else
            host=root@66.160.146.100
            opts+=(-o IdentitiesOnly=yes -i "${OLD_KEY:-$HOME/.ssh/multimodal-key_Hyperstack.pem}" -p 51966)
        fi ;;
    init|verify|env|smoke)
        id=${2:-}
        [[ $id =~ ^[1-9][0-9]{2,14}$ && $id != "$old" ]] ||
          { echo '需要新 A100 的数字 Instance ID。不可使用 Machine ID 或旧 ID。' >&2; exit 2; }
        host=${NEW_SSH:-vast-a100-200} ;;
    *)
        cat <<'HELP'
在本地 Git Bash 运行，先在 ~/.ssh/config 配置好新别名 vast-a100-200。
  bash vast-a100-move.sh inspect       查看旧机目录、环境候选与软件版本，只读
  bash vast-a100-move.sh prepare       在旧机 /workspace 下新增小型导出目录
  需要另加目录时，例如 EXTRA_DIRS=/workspace/models:/workspace/scripts bash vast-a100-move.sh prepare
  bash vast-a100-move.sh init 新ID     检查新机，配置 /data 和禁用默认 tmux
  按 prepare 与 init 显示的路径在 Vast 对两个 Docker 实例使用 Copy。
  额外目录按相同绝对路径复制，先确认目标为空。源和目标路径都保留末尾斜线。
  请先审查可能包含密钥的配置和脚本，名称过滤无法识别写进源码中的凭据。
  bash vast-a100-move.sh verify 新ID   核对所有清单文件的 SHA-256 和软链接
  bash vast-a100-move.sh env 新ID      恢复项目并新建 venv，按旧版包清单安装
  bash vast-a100-move.sh smoke 新ID    离线执行一次短的 Qwen3-4B vLLM 生成
只覆盖列入清单的实验数据、项目快照和可探测的 Hugging Face Hub 缓存。
工程快照会过滤 .git、常见私钥、.env 和虚拟环境。其余数据目录原样复制，请先检查。
大型目录走 Vast 自带复制。不要把 / 或 /root 作为复制目标。
HELP
        [[ $mode == help || $mode == --help ]] && exit 0 || exit 2 ;;
esac
[[ $host =~ ^[A-Za-z0-9][A-Za-z0-9@_.-]*$ ]] || { echo 'SSH 别名无效' >&2; exit 2; }
encode() { printf %s "$1" | base64 | tr -d '\r\n'; }
ssh "${opts[@]}" "$host" "python3 -Bu - $mode $id '$(encode "${OLD_PY:-}")' '$(encode "${OLD_PROJECT:-}")' '$(encode "${MODEL:-}")' '$(encode "${EXTRA_DIRS:-}")'" <<'PY'
import os, sys, subprocess as sp, re, base64, hashlib, json, shutil, fnmatch
from pathlib import Path as P
from tempfile import TemporaryDirectory
mode,expected=sys.argv[1:3]
def die(msg):
    raise SystemExit("停止 | "+msg)
def out(*args):
    return sp.check_output(list(map(str,args)), text=True).strip()
def decode(s):
    return base64.b64decode(s).decode()
manualpy,manualrepo,model,extras=map(decode,sys.argv[3:7])
os.umask(0o077)
old="65995073"
ws=P("/workspace")
home=P("/root")
data=P("/data")
hub_default=home/".cache/huggingface/hub"
source=expected==old
stage=ws/(("a100-export-" if source else "a100-import-")+old)
project=ws/"Repeat_SFT"
def exists(p):
    return p.exists() or p.is_symlink()
def under(p,root):
    return p==root or root in p.parents
def real(p):
    return p.expanduser().resolve(strict=True)
def human(n):
    return "%.3f GiB"%(n/2**30)
def gpu():
    host=out("hostname")
    labels=[os.getenv("CONTAINER_ID",""), os.getenv("VAST_CONTAINERLABEL",""), host]
    ids=[v.split(".")[-1] for v in labels if re.fullmatch(r"(?:[cC]\.)?\d+",v)]
    if not ids or any(i!=expected for i in ids):
        die(f"当前主机 {host}，实例标识 {ids}，期望 {expected}。核对 Direct SSH 和 Instance ID。")
    if os.geteuid()!=0 or not ws.is_dir():
        die("此脚本适用于以 root 登录、有 /workspace 的 Vast Docker 实例。")
    print(f"实例 {expected}    主机 {host}")
    rows=out("nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader,nounits")
    print("GPU / MiB / Driver   "+rows)
    if not source and (len(rows.splitlines())!=1 or "A100" not in rows or int(rows.split(",")[1])<38000):
        die("新机未识别为单卡 A100 40GB 或更大，请检查。")
    print(out("df","-h",ws,*([data] if data.is_dir() else [])))
    if data.is_dir():
        print("/data 实际路径",real(data))
gpu()
if mode=="init":
    if shutil.disk_usage(ws).total<190_000_000_000:
        die("新机 /workspace 总空间低于 190 GB，请确认租用的 Container Disk。")
    if not exists(data):
        d=ws/"data"
        if d.is_symlink():
            die(f"请先检查 {d} 的链接指向。")
        d.mkdir(exist_ok=True)
        data.symlink_to(d,target_is_directory=True)
    if not data.is_dir() or real(data) in (P("/"),ws,home) or not os.access(data,os.W_OK):
        die("现有 /data 的路径不适合作为本次接收目录。没有覆盖。")
    if shutil.disk_usage(data).total<190_000_000_000:
        die("/data 所在盘不足 190 GB，请核实。")
    marker=home/".no_auto_tmux"
    if not exists(marker):
        marker.touch(exist_ok=False)
    for d in [stage,hub_default]:
        if d.is_symlink():
            die(f"请先核对目标链接 {d}")
        d.mkdir(parents=True,exist_ok=True)
    for name,d in (("A 小型快照",stage),("B 数据",data),("C Hub（按需）",hub_default)):
        print(f"{name}   目标 {real(d)}/")
        if any(d.iterdir()):
            print("  注意，目标非空。复制前请检查是否会覆盖已有文件。")
    print("INIT_OK   /data 可用", human(shutil.disk_usage(data).free))
    sys.exit()
def summary(p):
    if p.is_dir():
        print(out("du","-sh","--",real(p)))
probe=r"""
import sys, json, importlib.metadata as m, re, os
norm=lambda s:re.sub("[-_.]+","-",s).lower()
names={}; special=[]
for d in m.distributions():
    name=d.metadata.get("Name","")
    if not name: continue
    key=norm(name)
    if key in names: continue
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",name) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.!+-]*",d.version or ""):
        special.append(key);continue
    names[key]=d.version
    direct=d.read_text("direct_url.json")
    if direct and any(k in direct for k in ["dir_info","vcs_info","file://"]):special.append(key)
hub=None
try:
    from huggingface_hub.constants import HF_HUB_CACHE
    hub=str(HF_HUB_CACHE)
except Exception:pass
cuda=""
try:
    import ast
    path=m.distribution("torch").locate_file("torch/version.py")
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,(ast.Assign,ast.AnnAssign)):
            target=node.target if isinstance(node,ast.AnnAssign) else node.targets[0]
            if isinstance(target,ast.Name) and target.id=="cuda":
                cuda=ast.literal_eval(node.value) or ""
except Exception:pass
print(json.dumps(dict(py="%d.%d"%sys.version_info[:2],exe=sys.executable,base=sys.base_prefix,cuda=cuda,
                      packages=names,special=special,hub=hub)))
"""
def python_info(p):
    try:
        return json.loads(sp.check_output([str(p),"-B","-c",probe],stderr=sp.DEVNULL, text=True,timeout=40).splitlines()[-1])
    except (KeyError,IndexError,ValueError,OSError,sp.SubprocessError):
        return None
def repo_candidates():
    if manualrepo:
        p=real(P(manualrepo))
        if p.name.lower()!="repeat_sft":die("请把 OLD_PROJECT 指向 Repeat_SFT 工程目录。")
        return [p]
    return list(dict.fromkeys(real(p) for root in (ws,home,data) if root.is_dir()
        for p in list(root.glob("Repeat_SFT"))+list(root.glob("*/Repeat_SFT")) if p.is_dir() and not under(p,stage)))
def pythons(repos):
    if manualpy:
        yield str(P(manualpy).expanduser())
        return
    for p in repos+[ws,home,data]:
        for pat in (".venv*/bin/python*","*venv*/bin/python","envs/*/bin/python","venvs/*/bin/python"):
            for e in sorted(p.glob(pat)):
                if e.name=="python" or (e.name=="python3" and not (e.parent/"python").exists()):
                    yield str(e)
    for pat in ("/venv/*/bin/python","/opt/venvs/*/bin/python","/opt/conda/envs/*/bin/python","/root/miniconda3/envs/*/bin/python"):
        for p in sorted(P("/").glob(pat[1:])):
            yield str(p)
    for s in ("python","python3"):
        if shutil.which(s):yield shutil.which(s)
def info_line(m):
    d=m["packages"]
    print(m["exe"],"Python",m["py"],"torch CUDA",m.get("cuda") or "?"," ".join(k+"="+d.get(k,"-") for k in ("torch","vllm","transformers","peft","triton")))
def inventory():
    print("目录占用（包括清单之外的目录，需自行核对）")
    for d in (ws,home):
        print(out("du","-xh","--max-depth=1",d))
        print("顶层普通文件（单独检查）",", ".join(sorted(p.name for p in d.iterdir()
              if p.is_file() and not p.name.startswith("."))) or "-")
    summary(data)
    if data.is_dir():
        print("数据盘顶层",", ".join(sorted(p.name for p in data.iterdir())[:40]))
    repos=repo_candidates()
    print("工程目录",[str(p) for p in repos])
    candidates=[]
    for s in dict.fromkeys(pythons(repos)):
        m=python_info(s)
        if not m:continue
        info_line(m)
        if all(k in m["packages"] for k in ("torch","vllm")):
            if not any(P(q["exe"]).parent==P(m["exe"]).parent for q in candidates):
                candidates.append(m)
    if len(candidates)!=1:
        print("请通过 OLD_PY=/绝对路径/bin/python 选定实际运行 vLLM 的 Python。")
    if len(repos)!=1:
        print("请通过 OLD_PROJECT=/绝对路径/Repeat_SFT 指定项目。")
    if mode=="inspect":
        for info in candidates:
            print("Hub 路径候选",info.get("hub") or hub_default)
            if info["special"]:print("需复核本地或 VCS 包",info["special"])
        sys.exit()
    if len(repos)!=1 or len(candidates)!=1:die("未选定唯一的项目和推理环境，未写入文件。")
    return repos[0], candidates[0]
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024**2),b""):h.update(chunk)
    return h.hexdigest()
def items(root):
    def err(e):raise e
    for dp,dirs,files in os.walk(root,followlinks=False,onerror=err):
        for name in sorted(dirs+files):
            p=P(dp)/name
            yield p,p.relative_to(root).as_posix()
def private(name):
    return any(fnmatch.fnmatch(name.lower(),pat) for pat in
         (".ssh",".aws",".gnupg",".netrc",".git-credentials",".env",".env.*","*.env","*.env.*","*.pem","*.p12","*.pfx",
          "id_rsa","id_ed25519","credentials.json","service-account*.json","token","stored_tokens",".vast_api_key"))
def ignored(name):
    return private(name) or name in (".git","__pycache__",".mypy_cache",".pytest_cache",".ruff_cache","node_modules",
           ".cache",".venv","venv",".ssh",".ipynb_checkpoints") or name.startswith(".venv") or name.endswith(".pyc")
def plan_code(repo):
    size=0;skip=[];entries=[]
    def err(e):raise e
    for dp,dirs,files in os.walk(repo,followlinks=False,onerror=err):
        for name in sorted(dirs+files):
            p=P(dp)/name
            rel=p.relative_to(repo)
            if ignored(name) or (p.is_dir() and (p/"pyvenv.cfg").exists()):
                skip.append(str(rel))
                if name in dirs:dirs.remove(name)
                continue
            if p.is_symlink():
                entries.append((p,rel))
            elif p.is_file():
                size+=p.stat().st_size;entries.append((p,rel))
            elif not p.is_dir():skip.append(str(rel))
    return size,skip,entries
def make_manifest(folder,outputs):
    with (folder/"manifest.jsonl").open("w") as f:
        for name,root in outputs.items():
            print("正在计算 SHA-256",name,str(root))
            n=size=links=0
            for p,rel in items(root):
                if p.is_symlink():
                    kind="link";value=os.readlink(p);links+=1
                    if not p.exists() or not under(p.resolve(),root):
                        print("需检查链接目标",p)
                elif p.is_dir():continue
                elif p.is_file():
                    st=p.stat();kind="sha256";value=digest(p);size+=st.st_size
                    if st.st_mtime_ns!=p.stat().st_mtime_ns or st.st_size!=p.stat().st_size:die(f"文件在计算时变化 {p}")
                    n+=1
                else:die(f"非常规文件 {p}，请先检查。")
                f.write(json.dumps([name,rel,kind,value])+"\n")
            print(name,n,"文件",links,"链接",human(size))
if mode in ("inspect","prepare"):
    repo,env=inventory()
    if exists(stage):die(f"已有 {stage}，未改动。要更新快照，请先把原快照改名。")
    if not (data/"repeat_sft").is_dir():die("旧机 /data/repeat_sft 不存在。")
    src=real(data)
    if src in (P("/"),home,ws) or under(stage,src) or under(repo,src) or under(src,repo):
        die("/data 的真实目录与工作区或代码重合。请按 inspect 输出分别规划路径。")
    payload={"data":src}
    hub=P(env.get("hub") or hub_default).expanduser()
    if hub.is_dir():
        h=real(hub)
        if under(h,src):
            env["hub_in_data"]=str(h.relative_to(src))
        elif h in (home,ws,P("/")) or under(stage,h) or under(src,h):
            die(f"请检查旧机 HF_HUB_CACHE 设置 {h}")
        elif any(h.iterdir()):
            payload["hub"]=h
    env["extras"]={}
    for idx,item in enumerate(filter(None,extras.split(":")),1):
        path=P(item)
        if not path.is_absolute() or not path.is_dir() or real(path)!=path or not (
            ws in path.parents or home in path.parents) or any(part.startswith(".") for part in path.parts):
            die(f"附加目录需为 /workspace 或 /root 下独立、非隐藏的真实目录 {path}")
        if any(under(path,other) or under(other,path) for other in
               [*payload.values(),repo,stage,project,ws/("a100-import-"+old)]):
            die(f"附加目录与其他目录重叠 {path}")
        key="D"+str(idx)
        payload[key]=path
        env["extras"][key]=str(path)
    for name,root in payload.items():
        for p,rel in items(root):
            if private(p.name) and not p.name.lower().endswith(".example"):
                die(f"{p} 可能含凭据。请先规划排除该路径的复制方案。")
            if p.name==".git":
                die(f"数据目录内发现 {p}，请先检查是否夹带私有凭据。")
    size,skip,entries=plan_code(repo)
    if size+256*2**20>shutil.disk_usage(ws).free:
        die(f"构建项目快照需要 {human(size)} 外加清单余量。旧机可用空间有限，请先核对工程中是否有大文件。")
    env.update(source=old,project=str(repo),trees=list(payload))
    print("项目文件快照",human(size),"跳过条目",len(skip),skip[:15])
    print("本地或 VCS 安装的包需复核",env["special"])
    with TemporaryDirectory(prefix="a100-staging-",dir=ws) as tmp:
        folder=P(tmp)/"export"
        code=folder/"Repeat_SFT"
        code.mkdir(parents=True)
        for p,rel in entries:
            dest=code/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest,follow_symlinks=False)
        (folder/"environment.json").write_text(json.dumps(env,indent=2))
        (folder/"skipped.txt").write_text("\n".join(skip)+"\n")
        make_manifest(folder,dict(payload,code=code))
        (folder/"READY").write_text(digest(folder/"manifest.jsonl")+" "+digest(folder/"environment.json"))
        folder.rename(stage)
    print("PREPARE_OK   请在 Vast 的 Copy 里逐项选择以下源目录，末尾保留 /")
    print("A 小型快照  ",str(stage)+"/")
    print("B 数据      ",str(src)+"/")
    if "hub" in payload:print("C Hub 缓存  ",str(payload["hub"])+"/")
    for k,extra in env["extras"].items():print(k,"附加目录，原路径复制至新机相同位置",extra+"/")
    print("暂勿在旧机继续写入待迁移目录。若需更新，请重新建立快照。")
    sys.exit()
if not data.is_dir() or real(data) in (ws,home,P("/")):die("请先在新机完成 init。")
if not (stage/"READY").is_file():die("缺少快照，请先完成 A 目录复制，检查有无多套一层目录。")
manifest=stage/"manifest.jsonl"
envfile=stage/"environment.json"
stamp=digest(manifest)+" "+digest(envfile)
if stamp!=(stage/"READY").read_text():die("快照清单损坏，请重新复制 A。")
m=json.loads(envfile.read_text())
if m.get("source")!=old or "data" not in m["trees"]:die("快照来源不符。")
roots={"code":stage/"Repeat_SFT","data":data,"hub":hub_default}
for key,item in m.get("extras",{}).items():
    path=P(item)
    if not re.fullmatch("D[0-9]+",key) or not (ws in path.parents or home in path.parents) or any(part.startswith(".") for part in path.parts):
        die("附加路径异常，请核对快照。")
    roots[key]=path
def verify():
    n=bad=size=0
    with manifest.open() as f:
        for line in f:
            name,rel,kind,value=json.loads(line)
            if rel.startswith("/") or ".." in P(rel).parts:die("非法清单路径。")
            p=roots[name]/rel
            try:
                if kind=="link":
                    ok=p.is_symlink() and os.readlink(p)==value
                    if ok and not p.exists():print("链接目标尚未就绪",p)
                else:
                    ok=p.is_file() and not p.is_symlink() and digest(p)==value
                    if ok:size+=p.stat().st_size
            except OSError:
                ok=False
            if not ok:
                bad+=1
                if bad<=15:print("缺失或不一致",p)
            n+=1
    if bad or not n:die(f"共 {n} 项，{bad} 项异常，保留旧机，先复查路径和复制状态。")
    print(f"VERIFY_OK   {n} 项   {human(size)}   所有清单内文件和链接匹配")
    print(out("df","-h",ws,data))
    info_line(m)
    print("需单独复核的本地包",m["special"])
    print("请用旧机的 inspect 输出复查工程外目录和独立脚本，核对 skipped.txt 中跳过的条目。")
if mode=="verify":
    verify()
    sys.exit()
v=project/".venv"
exe=v/"bin/python"
hub=hub_default
if "hub_in_data" in m:
    loc=P(m["hub_in_data"])
    if loc.is_absolute() or ".." in loc.parts:die("Hub 缓存路径异常。")
    hub=data/loc
if not re.fullmatch(r"3\.\d{1,2}",m["py"]):die("Python 版本号异常。")
package=m["packages"]
if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*",k) and
           re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.!+-]*",v0) for k,v0 in package.items()):
    die("软件包名称或版本号不合规范。")
if mode=="env":
    verify()
    if shutil.disk_usage(ws).free<20*2**30:print("当前不足 20 GiB，注意安装产生的大文件。")
    marker=project/".vast-source-snapshot"
    if exists(project):
        if project.is_symlink() or not marker.is_file() or marker.read_text()!=stamp:
            die(f"{project} 已存在且不是本次快照，不覆盖。")
    else:
        shutil.copytree(roots["code"],project,symlinks=True)
        marker.write_text(stamp)
    if m.get("project")==str(home/"Repeat_SFT"):
        alias=home/"Repeat_SFT"
        if not exists(alias):alias.symlink_to(project,target_is_directory=True)
        elif alias.resolve()!=project:print("注意，现有 /root/Repeat_SFT 已保留，改用 /workspace/Repeat_SFT。")
    if v.is_symlink():die("项目 .venv 是软链接，拒绝覆盖。")
    if not exists(v):
        pyver=m["py"]
        pym=shutil.which("python"+pyver)
        if not pym and "%d.%d"%sys.version_info[:2]==pyver:pym=sys.executable
        if shutil.which("uv"):
            sp.run(["uv","venv","--seed","--python",pym or pyver,str(v)],check=True)
        elif pym:
            sp.run([pym,"-m","venv",str(v)],check=True)
        else:die("请先在新机安装 Python "+pyver+" 或 uv，再运行 env。")
    if not exe.is_file() or not (v/"pyvenv.cfg").is_file():die("新建虚拟环境不完整，请检查。")
    if out(exe,"-c","import sys;print('%d.%d'%sys.version_info[:2])")!=m["py"]:
        die("虚拟环境 Python 次版本与旧机不一致。")
    lock=stage/"requirements-pinned.txt"
    lock.write_text("".join(k+"=="+value+"\n" for k,value in sorted(package.items())
                            if k not in {"pip","uv"}))
    if m["special"]:
        print("旧机含本地安装包，无法仅用版本号确定原安装来源。已写出",lock)
        die("请检查上面的包名及原安装方式，避免误装同名的第三方包。")
    cmd=[str(exe),"-m","pip","install","--no-cache-dir","-r",str(lock)]
    cu=re.search(r"\+(cu[0-9]{2,3})",package["torch"])
    if cu:cmd+=["--extra-index-url","https://download.pytorch.org/whl/"+cu.group(1)]
    sp.run(cmd,check=True)
    sp.run([str(exe),"-m","pip","check"],check=True)
    newinfo=python_info(exe)
    if not newinfo:die("新机环境无法读取。")
    info_line(newinfo)
    if m.get("cuda") and newinfo.get("cuda")!=m["cuda"]:
        die("PyTorch 的 CUDA 构建版本与旧机不一致，请核对 wheel。")
    for k in ("torch","vllm","transformers","triton","peft"):
        if package.get(k)!=newinfo["packages"].get(k):die("版本不符 "+k)
    sp.run([str(exe),"-c","import torch,vllm; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0),torch.version.cuda); print((torch.ones(8,device='cuda')+1).sum().item())"],check=True)
    print("ENV_OK   cd /workspace/Repeat_SFT && source .venv/bin/activate")
    if hub!=hub_default:print("后续运行请沿用 HF_HUB_CACHE =",hub)
    sys.exit()
if not exe.is_file():die("请先完成 env。")
if not model:
    choices=[p.name[8:].replace("--","/") for p in hub.glob("models--*") if
             p.name.lower() in ("models--qwen--qwen3-4b","models--qwen--qwen3-4b-base")]
    if len(choices)!=1:die("无法选定本地模型。请在命令前设置 MODEL=/模型绝对路径 或具体的 Hugging Face 模型名。")
    model=choices[0]
print("离线短推理",model,"若旧任务占用 GPU，请在 GPU 空闲时再试。")
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_CACHE=str(hub),
                  VLLM_NO_USAGE_STATS="1",VLLM_WORKER_MULTIPROC_METHOD="spawn")
smoke="""
from vllm import LLM, SamplingParams
import sys
if __name__=="__main__":
    engine=LLM(model=sys.argv[1],dtype="bfloat16",enforce_eager=True,
               gpu_memory_utilization=0.50,max_model_len=512,max_num_seqs=1)
    r=engine.generate(["2 + 3 ="],SamplingParams(temperature=0,max_tokens=12))
    assert r and r[0].outputs and r[0].outputs[0].token_ids
    print("SMOKE_OK",repr(r[0].outputs[0].text))
"""
sp.run([str(exe),"-c",smoke,model],check=True)
PY
