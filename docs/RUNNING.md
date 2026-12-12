# 运行、检查与恢复

`bash scripts/run.sh check`只输出解析后的配置，不启动Ray、不加载模型。`python3 scripts/validate_bundle.py`验证原实验参数和可搬迁路径。`source activate.sh; mkdir -p "$TMPDIR"; python scripts/preflight.py --imports`仅CPU导入，隐藏CUDA设备。

正式启动前应使用空闲的8卡节点、足够主机内存和持久盘。该配置每步保存Actor、草稿、优化器及数据游标，永久保留1/2/3/16及每32步快照、最近提交，磁盘预算应至少为TB量级并结合实际checkpoint大小规划。原运行有128 GiB Ray object store和256 GiB共享内存；不能用小共享内存的默认容器直接运行。

## 观察进度

```bash
source activate.sh
CASE=$(bash scripts/run.sh check | python3 -c 'import json,sys; print(json.load(sys.stdin)["paths"]["case"])')
cat "reports/joint_loss_function/$CASE/joint_state/active_pair.json"
tail -n 40 "logs/$CASE/driver.log"
cat "run/$CASE/status"
```

没有`active_pair.json`时表示尚未产生第一个已验证提交。训练step=A更新编号；drafter随联合训练同步更新，A128对应D128。查看日志时区需与机器环境核对。

## 安全停止和恢复

```bash
mkdir -p "run/$CASE"
touch "run/$CASE/STOP_REQUESTED"
# 等待STOPPED_SAFE.json、launcher退出与后台验证完成，再操作恢复。
rm "run/$CASE/STOP_REQUESTED"
nohup bash scripts/run.sh resume > logs/resume-launcher.log 2>&1 < /dev/null &
```

恢复入口自动读取本副本的committed指针，不从pending版本恢复。当前交付默认是官方A0/D0新实验；从旧A128实验导入需要额外复制完整联合checkpoint和游标，不能仅复制模型权重冒充续训。

## 同事机器上如何交付环境

提供者执行：

```bash
bash scripts/export_runtime.sh /path/to/runtime.tar.gz
```

接收者获取Git仓库、`runtime.tar.gz`及`.sha256`后，校验压缩包并在仓库根目录解压，运行路径修复：

```bash
sha256sum -c /path/to/runtime.tar.gz.sha256
tar -xzf /path/to/runtime.tar.gz -C .
python3 scripts/relocate_runtime.py --from-root "$(cat local/exported-runtime-root.txt)"
source activate.sh
mkdir -p "$TMPDIR"
python scripts/download_assets.py --models --data
python scripts/preflight.py --imports --hash-assets
```

环境包依赖Linux x86_64、匹配的glibc、NVIDIA驱动和宿主GPU；不是跨平台虚拟机。环境包中的源码可编辑安装路径会修复到接收者目录。输入模型和数据可单独复制，也可按固定revision从Hugging Face下载，下载脚本逐文件核验。

`--link`资产导入仅供同一pod快速只读复用，它会依赖源目录；当前交付使用独立复制，不采用该模式。
