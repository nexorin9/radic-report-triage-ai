# RADIC Report Triage AI

## Project Overview

RADIC Report Triage AI: Cross-validates PACS imaging AI reports with independent lesion detection model results, automatically identifying cases where AI reports state "no significant abnormality" while imaging shows suspected lesions, triggering mandatory manual review.

## Target Users

- Radiology physicians
- IT department
- Quality control office

## Core Features

- **DICOM Reading**: Supports reading local desensitized DICOM folders, extracting imaging metadata
- **AI Report Parsing**: Parses AI report JSON, extracting conclusion text and confidence scores
- **Cross-Validation**: Automatically flags cases where AI report and lesion detection results are inconsistent
- **Priority Scoring**: Calculates review priority based on lesion confidence × body part weighting
- **Workorder Generation**: Generates pending review workorders, supports JSON/JSONL format output
- **CLI Tool**: scan/list/export commands
- **REST API**: Workorder query, status update and other interfaces

## Tech Stack

- Python 3.10+
- pydicom: DICOM file reading
- typer + rich: CLI tool
- fastapi + uvicorn: REST API
- pytest + httpx: Testing

## Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Scan Imaging

```bash
python -m radic_report_triage_ai.src.cli scan \
  --dicom-folder data/sample_dicoms \
  --report-folder data/sample_reports \
  --output data/output
```

### View Workorders

```bash
python -m radic_report_triage_ai.src.cli list --status pending --limit 10
```

### Export Audit Report

```bash
python -m radic_report_triage_ai.src.cli export --format csv --output report.csv
python -m radic_report_triage_ai.src.cli export --format jsonl --output audit.jsonl
```

### Review Workorder

```bash
python -m radic_report_triage_ai.src.cli review <workorder_id> --accept --notes "Confirmed normal"
python -m radic_report_triage_ai.src.cli review <workorder_id> --reject --notes "Requires further examination"
```

### Start API Service

```bash
python -m radic_report_triage_ai.src.api
# Visit http://localhost:8000/docs for API documentation
```

## Project Structure

```
radic-report-triage-ai/
├── src/
│   ├── dicom_reader.py        # DICOM reading module
│   ├── ai_report_parser.py    # AI report parser
│   ├── lesion_detector_sim.py # Lesion detection simulator
│   ├── cross_validator.py     # Cross-validation engine
│   ├── priority_scorer.py     # Priority scorer
│   ├── workorder_generator.py # Workorder generator
│   ├── cli.py                 # CLI main command
│   └── api.py                 # REST API
├── data/
│   ├── sample_dicoms/         # Sample DICOM images
│   ├── sample_reports/        # Sample AI reports
│   └── output/                # Output directory
├── tests/                     # Test files
├── requirements.txt
└── README.md
```

## Data Format

### AI Report JSON

```json
{
  "patient_id": "P001",
  "study_uid": "1.2.3.4.5",
  "ai_conclusion": "No significant abnormality",
  "ai_confidence": 0.95,
  "report_timestamp": "2026-05-27T10:00:00"
}
```

### Lesion Detection JSON

```json
{
  "study_uid": "1.2.3.4.5",
  "lesion_coordinates": [120, 256, 180],
  "lesion_type": "nodule",
  "body_location": "lung_right_upper",
  "confidence": 0.78
}
```

## Configuration

Config file `priority_config.json` adjusts body part weighting values:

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

## License

MIT License

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
