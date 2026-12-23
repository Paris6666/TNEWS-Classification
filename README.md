# TNEWS 中文新闻标题主题分类

自然语言理解课程设计第 7 题。输入一条中文新闻标题，从 15 个主题中预测一个类别。可以用网页或命令行对比字符 TF-IDF＋线性 SVM、字级 TextCNN、中文 BERT 微调与 Qwen3-0.6B 零样本提示。网页支持批量分类、筛选模型分歧、导出 CSV 和查看混淆矩阵。

## 四模型测试结果

四种方法使用相同的 9,502 条本地测试标题，无效输出计入错误。下表百分数保留两位小数。

| 方法 | Accuracy | Macro-F1 | 无效输出（条） |
|---|---:|---:|---:|
| TF-IDF＋SVM | 53.19% | 50.69% | 0 |
| TextCNN | 48.10% | 45.27% | 0 |
| 中文 BERT | 55.16% | 54.02% | 0 |
| Qwen3-0.6B | 13.89% | 9.09% | 22 |

[主实验原始指标](runs/comparison-four/results.csv) · [分主题结果](runs/comparison-four/per_class.csv) · [典型案例](runs/comparison-four/error_cases.csv)

三组补充实验采用相同的 2,000 条验证标题，分别比较 [BERT 训练规模](runs/experiment-scale/results.csv)、[TextCNN 类别权重](runs/experiment-weights/results.csv)和 [Qwen3 提示策略](runs/validation-label-comparison/results.csv)。[实验记录](results/)保留了清洗统计、模型配置、提示模板和计时数据。

## 环境与运行顺序

在项目根目录使用 PowerShell。实验使用 Python 3.13.5、PyTorch 2.12.1+cu130 和 NVIDIA GeForce RTX 5060 Laptop GPU。下列安装命令适用于本次 CUDA 13.0 环境。其他环境可按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) 选择匹配的构建，CPU 运行时将后文的 `--device cuda` 改为 `--device cpu`。

```powershell
python -m pip install "torch==2.12.1+cu130" --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

首次运行网页时，按第 1、2、3、6 节依次准备数据、训练模型、获取 Qwen3 权重并生成四模型评测结果，再按第 9 节启动服务。第 5、7 节是可选的补充实验。已有本地数据和权重时可直接运行 `python web_server.py --device auto`，打开 [本地工作台](http://127.0.0.1:8765/)。

仓库保留汇总指标和精选案例。完整语料、逐条预测和模型权重在本地生成。重新训练时，硬件与运行环境差异可能影响结果。第 6 节的评测命令会更新网页读取的主指标与混淆矩阵，人工案例表及训练耗时汇总仍对应原实验。

## 实验清单

| 步骤 | 实施内容 | 完成标准 |
|---|---|---|
| 1. 准备数据 | 校验官方 TNEWS ZIP，按标题去重，移除同标题异标签组，固定分层划分 | 46,336 条训练、2,000 条验证、9,502 条测试，三集合均覆盖 15 类且标题键无交集 |
| 2. 传统基线 | 训练字符 1–3 gram TF-IDF 和 LinearSVC，验证集比较三个 C | 保存最佳模型、参数比较和完整测试预测 |
| 3. 深度学习 | 从训练集建字表，训练 TextCNN，用验证集 Macro-F1 选检查点 | 保存每轮日志、最佳权重和完整测试预测 |
| 4. 预训练与大模型 | 微调中文 BERT，在本地运行 Qwen3-0.6B 零样本分类 | 保存 BERT 检查点，记录模型修订、完整提示词、解码配置、耗时和无效输出数 |
| 5. 统一评测 | 按样本 ID 对齐各方法的测试预测 | 输出 Accuracy、15 类 Macro-F1、各类 F1 和样本数、混淆矩阵 |
| 6. 报告与演示 | 查看最常混淆的主题和少数类，整理实际结果、仓库与原型 | 课程报告、演示视频和可运行代码使用一致的结果版本 |

## 1. 数据与划分

把 TNEWS 压缩包保存为 `data/raw/tnews_public.zip`。程序校验其 MD5 `38186ed0a751bc33e3ae0c1b59319777`。本地评测使用原包有标签的训练集和验证集，原验证集去重后用于本地测试。[PaddleNLP 数据包](https://bj.bcebos.com/paddlenlp/datasets/tnews_public.zip) · [CLUE 项目](https://github.com/CLUEbenchmark/CLUE)

所有方法的文本输入都是 `sentence` 字段。去重依据 Unicode NFKC 与移除空白后的标题键，模型输入保留原文标点。同标题出现多个标签时整组剔除，同标签重复优先保留原验证集记录，再按原行号取第一条。训练集候选按原行号排序，使用种子 42 按标签分层留出 2,000 条。

```powershell
New-Item -ItemType Directory -Force -Path data/raw
Invoke-WebRequest -Uri https://bj.bcebos.com/paddlenlp/datasets/tnews_public.zip -OutFile data/raw/tnews_public.zip
python prepare_data.py
```

查看 `data/processed/stats.json` 的清洗统计、划分数和各类别分布。

## 2. 训练两条有监督路线

```powershell
python train_svm.py
python train_textcnn.py --device cuda
```

- SVM 比较 `C=0.1、1、10`，按验证集 Macro-F1 选模型。词表与 IDF 只在训练集拟合。
- TextCNN 使用 64 维字嵌入、宽度 3/4/5 的卷积各 32 个通道、Dropout 0.3。Adam 学习率 0.001，batch size 64，最多 10 轮，连续 3 轮无提升则早停。
- 各方法的 `runs/<方法>/run.json` 记录参数与验证结果，`test.jsonl` 保存测试预测。

## 3. 运行本地零样本模型

在 `models/Qwen3-0.6B` 准备 Qwen3-0.6B 的模型和 tokenizer，使用修订 `c1899de289a04d12100db370d81485cdf75e47ca`。本次环境使用 Transformers 5.3.0。提示词提供 15 个类别编号及名称，逐条提供一个标题，示例数为 0。关闭思考模式，使用贪心解码。接受类别表中的完整类号，以及类号和其精确匹配的类名。[Qwen3-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)

```powershell
$qwenRevision = 'c1899de289a04d12100db370d81485cdf75e47ca'
hf download Qwen/Qwen3-0.6B --revision $qwenRevision --local-dir models/Qwen3-0.6B
python predict_llm.py --model models/Qwen3-0.6B --revision $qwenRevision --device cuda --split validation --limit 256 --batch-size 64 --output-dir runs/llm-validation-calibrated
python predict_llm.py --model models/Qwen3-0.6B --revision $qwenRevision --device cuda --batch-size 64
```

第一次验证使用少量有标签验证标题检查输出。正式测试使用固定的同一批 9,502 个标题。若要重跑 LLM，请给它一个新的 `--output-dir`，避免覆盖已有预测。

## 4. 评测与分析

```powershell
python evaluate.py
```

`runs/comparison/results.csv` 是总表，`per_class.csv` 可筛选各类指标和样本数，`metrics.json` 记录常见混淆，`*-confusion.csv` 含完整计数矩阵。主要比较使用完全相同的测试 ID。无效 LLM 输出计错并单列，Macro-F1 对固定 15 类取平均。

上述命令用于首轮三模型评测。网页使用第 6 节生成的四模型结果，保存在 `runs/comparison-four/`。

## 5. 错例与 Qwen3 输出格式对照

[四模型案例表](runs/comparison-four/error_cases.csv)记录样本 ID、真实类名、四种预测和选例分析。它用于展示错误类型和标签歧义。各错误类型的总体频率应从全量混淆矩阵读取。

输出格式对照使用全部 2,000 条验证标题。两种设置使用相同的模型修订、类别表、标题、批大小和贪心解码，只修改提示词要求返回类号或中文类名。两种解析器都接受类号与对应类名完全匹配的组合，随后映射到同一类号。其他无法解析的输出计错。

```powershell
python predict_llm.py --model models/Qwen3-0.6B --revision $qwenRevision --device cuda --batch-size 64 --split validation --answer-format id --output-dir runs/llm-validation-id
python predict_llm.py --model models/Qwen3-0.6B --revision $qwenRevision --device cuda --batch-size 64 --split validation --answer-format name --output-dir runs/llm-validation-name
python evaluate.py --split validation --methods llm-validation-id llm-validation-name --output-dir runs/validation-format-comparison
```

对照结果保存在 `runs/validation-format-comparison`。查看 Macro-F1 和各类 `predicted_count`，结合真实样本数判断预测集中程度。首轮测试结果用于三模型主对比。

另用共同解析规则做一次诊断。该规则接受任一合法类号、任一精确类名或一致的类号与类名组合。类号提示原本只有 3 条无法解析，三条都返回了不存在的类号 `105`，因此共同规则下可复用类号版预测。类名提示用同样参数复跑，逐条保存回复并核对原严格计分的预测。

```powershell
python predict_llm.py --model models/Qwen3-0.6B --revision $qwenRevision --device cuda --batch-size 64 --split validation --answer-format name --accept-either-format --output-dir runs/llm-validation-name-shared-parser
python evaluate.py --split validation --methods llm-validation-id llm-validation-name-shared-parser --output-dir runs/validation-label-comparison
```

## 6. 预训练中文 BERT 微调

第 7 题列举的候选方法可组成四类方法。TF-IDF＋SVM 代表传统机器学习，TextCNN 代表从随机初始化开始训练的深度模型，BERT 代表用带标签数据微调预训练语言模型，Qwen3 代表零样本 LLM 提示。

使用 Google 发布的 `google-bert/bert-base-chinese`，修订为 `8f23c25b06e129b6c986331a13d8d025a92cf0ea`。对预训练编码器和新接的 15 类分类头一起微调，使用同一份 46,336 条训练数据与 2,000 条验证数据。标题完整编码，按批动态补齐。以验证集 Macro-F1 选择检查点，再在原 9,502 条测试标题上运行一次。[中文 BERT 模型卡](https://huggingface.co/google-bert/bert-base-chinese) · [BERT 论文](https://aclanthology.org/N19-1423/)

固定随机种子 42、batch size 32，训练 3 轮。优化器使用 AdamW，峰值学习率为 `2e-5`，前 10% 的训练步预热，之后线性衰减。CUDA 设备支持 BF16 时使用混合精度。

```powershell
$bertRevision = '8f23c25b06e129b6c986331a13d8d025a92cf0ea'
hf download google-bert/bert-base-chinese config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors --revision $bertRevision --local-dir models/bert-base-chinese
python train_bert.py --model models/bert-base-chinese --device cuda
python evaluate.py --methods svm textcnn bert llm --output-dir runs/comparison-four
```

四类测试结果保存到 `runs/comparison-four`，BERT 训练参数和各轮指标见 `runs/bert/run.json`。Qwen3 继续使用首轮全量测试预测，输出格式对照使用验证集。

## 7. 训练数据规模与类别权重对照

以下补充实验使用固定的 2,000 条验证标题。四类方法的 9,502 条测试结果作为主结果。

### BERT 训练数据规模

按标签分层抽取 50% 训练数据，再从其中按标签抽取 25% 训练数据，固定种子 42。三个规模是 11,584、23,168 和 46,336 条，均覆盖 15 类。每个规模使用相同的预训练权重、batch size 32、学习率和 3 轮训练，以验证集 Macro-F1 选择权重。复用原全量 BERT 检查点及训练记录。

```powershell
python prepare_scale_subsets.py
python train_bert.py --device cuda --train-file data/processed/scale/train-25.jsonl --prediction-split validation --output-dir runs/ablations/bert-25
python train_bert.py --device cuda --train-file data/processed/scale/train-50.jsonl --prediction-split validation --output-dir runs/ablations/bert-50
python train_bert.py --device cuda --predict-checkpoint runs/bert/checkpoint --prediction-split validation --output-dir runs/ablations/bert-100
python evaluate.py --runs-dir runs/ablations --split validation --methods bert-25 bert-50 bert-100 --output-dir runs/experiment-scale
```

比较 Accuracy、Macro-F1 和各自的训练时间。训练轮数固定，样本数较大的设置同时有更多优化步数，曲线描述这套训练预算下的样本量与效果关系。

### TextCNN 类别权重

用相同 seed、训练数据、模型结构、训练轮数上限和选权重规则，比较普通交叉熵与按训练频次加权的交叉熵。类别权重为训练总样本数除以类别数与该类训练样本数的乘积。报告整体 Accuracy、Macro-F1，并重点比较训练集中样本最少的股票、故事和房产。

```powershell
python train_textcnn.py --device cuda --class-weight none --prediction-split validation --output-dir runs/ablations/textcnn-unweighted
python train_textcnn.py --device cuda --class-weight balanced --prediction-split validation --output-dir runs/ablations/textcnn-balanced
python evaluate.py --runs-dir runs/ablations --split validation --methods textcnn-unweighted textcnn-balanced --output-dir runs/experiment-weights
```

## 8. 四模型命令行演示

交互模式在启动时加载四个本地模型。输入一条标题后，会列出 SVM、TextCNN、BERT 和 Qwen3 的预测类号及中文类名。输入 `:q` 结束，单条演示可用 `--title`。

```powershell
python demo.py --device cuda
python demo.py --device cuda --title "大连5支足球队周末全部取胜，你怎么看？"
```

运行前准备数据标签表、前三种方法的训练检查点和本地 Qwen3 权重，获取与训练步骤见上文。Qwen3 采用四模型主表中的类号提示和原解析规则，无法解析的回复会在终端明确标出。四模型错例表保存在 `runs/comparison-four/error_cases.csv`，其中的样本 ID 可对应到测试数据。

录制或答辩演示可依次使用下面三个测试标题。

| 标题 | 真实类别 | 展示重点 |
|---|---|---|
| 大连5支足球队周末全部取胜，你怎么看？ | 体育 | 主题明确的案例 |
| 区块链投资心得，能做到就不会亏钱 | 财经 | 财经与科技线索同时出现 |
| 如何看待这两周A股的走势？ | 股票 | 股票小类与通用财经类别的区分 |

## 9. 浏览器演示与录屏

本地网页沿用命令行演示的推理代码。服务启动后会加载并预热模型。页面就绪后，选择一种模型算法或「四模型对比」，再输入标题或点击预设标题。单模型模式运行选中的算法，四模型对比依次执行四种算法。

```powershell
python web_server.py --device cuda
```

浏览器打开 `http://127.0.0.1:8765/`。选择算法并输入标题或使用演示案例，再点击「开始预测」。切换到批量分类后，每行输入一条标题，每批最多 20 条。四模型对比可筛选预测分歧，点击「导出 CSV」可下载完整批次。

测试集指标和混淆矩阵来自四个模型在同一固定测试集上的 9,502 条记录。点击矩阵格子可查看对应测试标题，每格最多展示 6 条，优先显示带人工分析的案例。补充实验图使用 2,000 条验证标题，展示训练数据规模、类别权重和提示策略三组对照。典型案例分析记录在 `runs/comparison-four/error_cases.csv`。

录屏可先自填一条标题，用 BERT 展示单条分类，再切换到批量分类和四模型对比，填入全部演示案例并开始预测。筛选有分歧的标题后，可以结合混淆矩阵和典型案例解释预测差异。终端按 `Ctrl+C` 停止服务。
