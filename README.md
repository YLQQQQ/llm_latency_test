# LLM Latency Profiler

这是一个面向本地小模型推理的工程化基准项目，目标是在单次完整推理里同时拿到：

- 总推理时延
- Prefill 时延
- Decode 每一步时延
- 每个 Transformer block 的完整执行时延
- 可导出的 JSON 结果，便于后续画图或做统计分析

## 推荐模型

如果你的 GTX 1650 是 4GB 显存，建议先从这些模型开始：

- `Qwen/Qwen2.5-0.5B-Instruct`
- `gpt2`
- 你的本地小模型路径

如果显存更宽松，也可以尝试更小参数但更实用的指令模型，例如：

- `Qwen/Qwen2.5-0.5B-Instruct`
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

默认脚本使用 `Qwen/Qwen2.5-0.5B-Instruct`，这是一个更适合做 LLM 生成测试的小型指令模型。你可以先确认流程和计时逻辑，再切换成自己的模型。

## 安装

先安装与你显卡驱动匹配的 PyTorch CUDA 版本，然后再安装工程依赖。

示例：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

如果你的 CUDA 版本不是 12.1，请把上面的 wheel 地址换成和驱动匹配的版本。

## 运行

如果你在仓库根目录直接运行，这个工程已经支持不先安装就启动 CLI：

python -m llm_latency_profiler.cli

```powershell
python -m llm_latency_profiler.cli --model Qwen/Qwen2.5-0.5B-Instruct --device cuda --dtype float16 --max-new-tokens 16 --output results.json
```

如果这台机器没有外网，先把模型下载到本地目录，然后直接传本地路径，或者加上 `--local-files-only` 避免访问 Hugging Face：

```powershell
python -m llm_latency_profiler.cli --model C:\models\Qwen2.5-0.5B-Instruct --device cuda --dtype float16 --local-files-only
```

默认会优先走 `https://hf-mirror.com`，如果你想切回官方站点，可以显式传：

```powershell
python -m llm_latency_profiler.cli --hf-endpoint https://huggingface.co
```

如果你想把命令注册到环境里，还是推荐先安装为可编辑包：

```powershell
llm-latency-profiler --model Qwen/Qwen2.5-0.5B-Instruct --device cuda --dtype float16 --max-new-tokens 16 --output results.json
```

## 输出内容

控制台会打印：

- 模型信息
- 输入 token 数
- 生成 token 数
- Prefill / Decode / Total 时延
- 每层 Transformer block 的聚合时延表

JSON 文件里会额外保留：

- 每一步 decode 的时延
- 每个 block 每次调用的原始记录
- 每层汇总统计

## 设计说明

这个工程不是简单地调用 `generate()` 然后粗略计时，而是显式拆成：

1. Prompt prefill
2. Cache-based decode loop
3. 每个 Transformer block 的前向 hook 计时

这样你可以直接比较：

- 不同模型之间的层级耗时差异
- 不同 prompt 长度对 prefill 的影响
- 不同新 token 数对 decode 的影响

## 你接下来最可能想做的事

1. 把默认模型换成你自己的本地模型路径
2. 跑一次基准，把 `results.json` 导出后做曲线图
3. 如果你要做服务化部署，我可以继续把它改成 FastAPI 服务
