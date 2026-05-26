# 影像AI报告优先审核触发器 (RADIC Report Triage AI)

## 项目概述

影像AI报告优先审核触发器：对PACS影像AI报告与独立病灶检测模型结果进行交叉验证，自动识别「未见明显异常」但影像存在疑似病灶的案例，强制触发人工复核。

## 目标用户

- 影像科医生
- 信息科
- 质控办

## 核心功能

- **DICOM读取**: 支持本地脱敏DICOM文件夹读取，提取影像元数据
- **AI报告解析**: 解析AI报告JSON，提取结论文本与置信度
- **交叉验证**: AI报告与病灶检测结果不一致时自动标记
- **优先级评分**: 根据病灶置信度×部位加权计算复核优先级
- **工单生成**: 生成待复核工单，支持JSON/JSONL格式输出
- **CLI工具**: scan/list/export等命令
- **REST API**: 工单查询、状态更新等接口

## 技术栈

- Python 3.10+
- pydicom: DICOM文件读取
- typer + rich: CLI工具
- fastapi + uvicorn: REST API
- pytest + httpx: 测试

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 扫描影像

```bash
python -m radic_report_triage_ai.src.cli scan \
  --dicom-folder data/sample_dicoms \
  --report-folder data/sample_reports \
  --output data/output
```

### 查看工单

```bash
python -m radic_report_triage_ai.src.cli list --status pending --limit 10
```

### 导出售侧报告

```bash
python -m radic_report_triage_ai.src.cli export --format csv --output report.csv
python -m radic_report_triage_ai.src.cli export --format jsonl --output audit.jsonl
```

### 复核工单

```bash
python -m radic_report_triage_ai.src.cli review <workorder_id> --accept --notes "确认无异常"
python -m radic_report_triage_ai.src.cli review <workorder_id> --reject --notes "需进一步检查"
```

### 启动API服务

```bash
python -m radic_report_triage_ai.src.api
# 访问 http://localhost:8000/docs 查看API文档
```

## 项目结构

```
radic-report-triage-ai/
├── src/
│   ├── dicom_reader.py        # DICOM读取模块
│   ├── ai_report_parser.py    # AI报告解析
│   ├── lesion_detector_sim.py # 病灶检测模拟器
│   ├── cross_validator.py     # 交叉验证引擎
│   ├── priority_scorer.py     # 优先级评分
│   ├── workorder_generator.py # 工单生成
│   ├── cli.py                 # CLI主命令
│   └── api.py                 # REST API
├── data/
│   ├── sample_dicoms/         # 样例DICOM影像
│   ├── sample_reports/        # 样例AI报告
│   └── output/                # 输出目录
├── tests/                     # 测试文件
├── requirements.txt
└── README.md
```

## 数据格式

### AI报告JSON

```json
{
  "patient_id": "P001",
  "study_uid": "1.2.3.4.5",
  "ai_conclusion": "未见明显异常",
  "ai_confidence": 0.95,
  "report_timestamp": "2026-05-27T10:00:00"
}
```

### 病灶检测JSON

```json
{
  "study_uid": "1.2.3.4.5",
  "lesion_coordinates": [120, 256, 180],
  "lesion_type": "nodule",
  "body_location": "lung_right_upper",
  "confidence": 0.78
}
```

## 配置

配置文件 `priority_config.json` 用于调整部位加权值：

```json
{
  "body_part_weights": {
    "lung": 1.5,
    "liver": 1.3,
    "brain": 1.8,
    "kidney": 1.0,
    "extremity": 0.5
  }
}
```

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |