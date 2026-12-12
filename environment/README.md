# 实际运行环境与交付策略

环境来自已跑通的分块32实验，Python 3.12.12 / CUDA Toolkit 13.0，完整包列表见`requirements-observed.txt`和`inventory.json`。关键组件包括Torch2.13.0、SGLang0.5.18、Ray2.58.0、Transformers5.12.1、Megatron-Core0.16.0rc0、TransformerEngine2.16.1+c9877beb、FlashInfer0.6.17及本地编译Apex/torch_memory_saver。

`requirements-observed.txt`用于审计，不能将pip解析结果当作原二进制环境。特别是本地编译扩展、Torch/CUDA ABI、editable source以及SGLang本地改动，单独pip freeze无法保真。本次优先交付原venv、独立Python和CUDA toolkit的完整复制；scripts/relocate_runtime.py修复shebang、editable finder、metadata和软链接。

所有源码worktree的commit与逐文件哈希见`provenance/source_files.json`；补丁同时记录tracked文件差异。Slime主工作副本没有独立Git元数据，按源文件哈希和原实验参数保留来源。SpecForge的训练输出、权重、上游.git、缓存与测试临时产物不打包。

## 系统依赖

同原pod的Ubuntu24.04最稳妥；系统需提供git、rsync、bash、procps、util-linux、NVIDIA container runtime和驱动。native扩展可能需要libnuma、libibverbs、librdmacm、libstdc++、libgomp、libssl等动态库。提供`Dockerfile.runtime`作为接收环境快照的容器示例，未宣称在本次整理期间完成Docker构建验证。

## 建议验证顺序

1. 配置/路径等价检查（无GPU）。
2. 原环境导入和模型数据哈希检查（无GPU）。
3. 损失/梯度/optimizer等价、staleness、后台提交及恢复的CPU测试。
4. 空闲同规格机器上完成首个rollout、update、提交校验并确认下一轮开始。

第4步本次不执行，因为pod正在运行Frozen；请以`docs/VALIDATION.md`为实际已完成范围，不能将CPU通过视作已在搬迁路径跑完GPU端到端训练。
