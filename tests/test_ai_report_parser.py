"""AI 报告解析器单元测试"""

import sys
import os
import json
from pathlib import Path

# 添加项目根目录到 sys.path 以支持直接导入
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from src.ai_report_parser import (
    AiReportLoader,
    AiReportBatchLoader,
    AiReport,
    parse_conclusion,
    validate_report_schema,
    parse_ai_report_from_data,
    get_reports_by_conclusion,
    get_high_confidence_reports,
    ReportMapper,
    PairedInfo,
    MappingStats,
)


class TestAiReportLoader:
    """测试 AiReportLoader 类"""

    def test_load_from_json_success(self, tmp_path):
        """测试成功加载 JSON 文件"""
        report_data = {
            "patient_id": "P12345",
            "study_uid": "1.2.3.4.5",
            "ai_conclusion": "未见明显异常",
            "ai_confidence": 0.95,
            "report_timestamp": "2024-01-15T10:30:00",
            "model_name": "CT-Lung-Nodules-v2",
        }
        json_file = tmp_path / "report1.json"
        json_file.write_text(json.dumps(report_data), encoding="utf-8")

        loader = AiReportLoader()
        result = loader.load_from_json(str(json_file))

        assert result is not None
        assert result.patient_id == "P12345"
        assert result.study_uid == "1.2.3.4.5"
        assert result.ai_conclusion == "未见明显异常"
        assert result.ai_confidence == 0.95

    def test_load_from_json_nonexistent(self):
        """测试加载不存在的文件"""
        loader = AiReportLoader()
        result = loader.load_from_json("/nonexistent/file.json")
        assert result is None

    def test_load_from_json_invalid_json(self, tmp_path):
        """测试加载无效 JSON"""
        json_file = tmp_path / "invalid.json"
        json_file.write_text("{invalid json content", encoding="utf-8")

        loader = AiReportLoader()
        result = loader.load_from_json(str(json_file))
        assert result is None

    def test_load_from_json_missing_fields(self, tmp_path):
        """测试加载缺少必要字段的 JSON"""
        incomplete_data = {
            "patient_id": "P12345",
            "study_uid": "1.2.3.4.5",
            # 缺少 ai_conclusion 和 ai_confidence
        }
        json_file = tmp_path / "incomplete.json"
        json_file.write_text(json.dumps(incomplete_data), encoding="utf-8")

        loader = AiReportLoader()
        result = loader.load_from_json(str(json_file))
        assert result is None

    def test_load_from_json_invalid_confidence(self, tmp_path):
        """测试加载 ai_confidence 超出范围"""
        report_data = {
            "patient_id": "P12345",
            "study_uid": "1.2.3.4.5",
            "ai_conclusion": "正常",
            "ai_confidence": 1.5,  # 超出 [0, 1] 范围
        }
        json_file = tmp_path / "invalid_confidence.json"
        json_file.write_text(json.dumps(report_data), encoding="utf-8")

        loader = AiReportLoader()
        result = loader.load_from_json(str(json_file))
        assert result is None

    def test_load_from_dict_success(self):
        """测试从字典加载"""
        data = {
            "patient_id": "P67890",
            "study_uid": "9.8.7.6.5",
            "ai_conclusion": "疑似肺结节",
            "ai_confidence": 0.75,
        }
        loader = AiReportLoader()
        result = loader.load_from_dict(data)

        assert result is not None
        assert result.patient_id == "P67890"
        assert result.ai_conclusion == "疑似肺结节"

    def test_load_from_dict_missing_fields(self):
        """测试从字典加载缺失字段"""
        data = {"patient_id": "P12345"}  # 缺少其他必要字段
        loader = AiReportLoader()
        result = loader.load_from_dict(data)
        assert result is None


class TestAiReportBatchLoader:
    """测试 AiReportBatchLoader 类"""

    def test_load_folder_success(self, tmp_path):
        """测试批量加载文件夹"""
        for i in range(3):
            report_data = {
                "patient_id": f"P{i}",
                "study_uid": f"1.2.3.4.{i}",
                "ai_conclusion": "正常",
                "ai_confidence": 0.9,
            }
            json_file = tmp_path / f"report{i}.json"
            json_file.write_text(json.dumps(report_data), encoding="utf-8")

        batch_loader = AiReportBatchLoader()
        results = batch_loader.load_folder(str(tmp_path))

        assert len(results) == 3
        assert all(r.patient_id.startswith("P") for r in results)

    def test_load_folder_empty(self, tmp_path):
        """测试加载空文件夹"""
        batch_loader = AiReportBatchLoader()
        results = batch_loader.load_folder(str(tmp_path))
        assert results == []

    def test_load_folder_nonexistent(self):
        """测试加载不存在的文件夹"""
        batch_loader = AiReportBatchLoader()
        results = batch_loader.load_folder("/nonexistent/folder")
        assert results == []

    def test_load_files(self, tmp_path):
        """测试批量加载指定文件列表"""
        files = []
        for i in range(2):
            report_data = {
                "patient_id": f"P{i}",
                "study_uid": f"1.2.3.4.{i}",
                "ai_conclusion": "正常",
                "ai_confidence": 0.85,
            }
            json_file = tmp_path / f"report{i}.json"
            json_file.write_text(json.dumps(report_data), encoding="utf-8")
            files.append(str(json_file))

        batch_loader = AiReportBatchLoader()
        results = batch_loader.load_files(files)

        assert len(results) == 2


class TestParseConclusion:
    """测试 parse_conclusion 函数"""

    def test_parse_conclusion_normal(self):
        """测试正常解析"""
        report = AiReport(
            patient_id="P1",
            study_uid="S1",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
        )
        conclusion, confidence = parse_conclusion(report)
        assert conclusion == "未见明显异常"
        assert confidence == 0.95

    def test_parse_conclusion_with_lesion(self):
        """测试有病灶的报告"""
        report = AiReport(
            patient_id="P2",
            study_uid="S2",
            ai_conclusion="疑似肺结节",
            ai_confidence=0.72,
        )
        conclusion, confidence = parse_conclusion(report)
        assert conclusion == "疑似肺结节"
        assert confidence == 0.72


class TestValidateReportSchema:
    """测试 validate_report_schema 函数"""

    def test_validate_valid_report(self):
        """测试验证有效报告"""
        report = {
            "patient_id": "P12345",
            "study_uid": "1.2.3.4.5",
            "ai_conclusion": "正常",
            "ai_confidence": 0.9,
        }
        assert validate_report_schema(report) is True

    def test_validate_missing_field(self):
        """测试验证缺少字段"""
        report = {
            "patient_id": "P12345",
            "study_uid": "1.2.3.4.5",
            # 缺少 ai_conclusion
            "ai_confidence": 0.9,
        }
        assert validate_report_schema(report) is False

    def test_validate_invalid_confidence_type(self):
        """测试验证无效置信度类型"""
        report = {
            "patient_id": "P12345",
            "study_uid": "1.2.3.4.5",
            "ai_conclusion": "正常",
            "ai_confidence": "high",  # 应该是数值
        }
        assert validate_report_schema(report) is False

    def test_validate_confidence_out_of_range(self):
        """测试验证置信度超出范围"""
        for invalid_confidence in [-0.1, 1.5, 100]:
            report = {
                "patient_id": "P12345",
                "study_uid": "1.2.3.4.5",
                "ai_conclusion": "正常",
                "ai_confidence": invalid_confidence,
            }
            assert validate_report_schema(report) is False


class TestGetReportsByConclusion:
    """测试 get_reports_by_conclusion 函数"""

    def test_filter_by_conclusion(self):
        """测试按结论筛选"""
        reports = [
            AiReport("P1", "S1", "未见明显异常", 0.95),
            AiReport("P2", "S2", "疑似肺结节", 0.72),
            AiReport("P3", "S3", "未见明显异常", 0.88),
        ]
        normal_reports = get_reports_by_conclusion(reports, "未见明显异常")
        assert len(normal_reports) == 2
        assert all(r.ai_conclusion == "未见明显异常" for r in normal_reports)


class TestGetHighConfidenceReports:
    """测试 get_high_confidence_reports 函数"""

    def test_filter_high_confidence(self):
        """测试高置信度筛选"""
        reports = [
            AiReport("P1", "S1", "正常", 0.95),
            AiReport("P2", "S2", "正常", 0.75),
            AiReport("P3", "S3", "正常", 0.82),
        ]
        high_conf = get_high_confidence_reports(reports, threshold=0.8)
        assert len(high_conf) == 2
        assert all(r.ai_confidence >= 0.8 for r in high_conf)

    def test_filter_with_custom_threshold(self):
        """测试自定义阈值"""
        reports = [
            AiReport("P1", "S1", "正常", 0.95),
            AiReport("P2", "S2", "正常", 0.85),
            AiReport("P3", "S3", "正常", 0.70),
        ]
        high_conf = get_high_confidence_reports(reports, threshold=0.9)
        assert len(high_conf) == 1


class TestAiReportDataclass:
    """测试 AiReport 数据类"""

    def test_to_dict(self):
        """测试转换为字典"""
        report = AiReport(
            patient_id="P12345",
            study_uid="1.2.3.4.5",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            report_timestamp="2024-01-15T10:30:00",
            model_name="CT-Lung-v2",
        )
        result = report.to_dict()

        assert result["patient_id"] == "P12345"
        assert result["study_uid"] == "1.2.3.4.5"
        assert result["ai_conclusion"] == "未见明显异常"
        assert result["ai_confidence"] == 0.95
        assert result["model_name"] == "CT-Lung-v2"

    def test_optional_fields_none(self):
        """测试可选字段为 None"""
        report = AiReport(
            patient_id="P1",
            study_uid="S1",
            ai_conclusion="正常",
            ai_confidence=0.9,
        )
        assert report.report_timestamp is None
        assert report.model_name is None
        assert report.lesion_coordinates is None


class TestParseAiReportFromData:
    """测试 parse_ai_report_from_data 函数"""

    def test_parse_with_all_fields(self):
        """测试解析完整数据"""
        data = {
            "patient_id": "P12345",
            "study_uid": "1.2.3.4.5",
            "ai_conclusion": "疑似肺结节",
            "ai_confidence": 0.75,
            "report_timestamp": "2024-01-15T10:30:00",
            "model_name": "CT-Lung-Nodules-v2",
            "lesion_coordinates": [[120, 250], [130, 260]],
            "lesion_type": "肺结节",
        }
        report = parse_ai_report_from_data(data)

        assert report.patient_id == "P12345"
        assert report.study_uid == "1.2.3.4.5"
        assert report.ai_conclusion == "疑似肺结节"
        assert report.ai_confidence == 0.75
        assert report.lesion_coordinates == [[120, 250], [130, 260]]
        assert report.lesion_type == "肺结节"
        assert report.raw_data == data

    def test_parse_with_minimal_fields(self):
        """测试解析最小字段"""
        data = {
            "patient_id": "P1",
            "study_uid": "S1",
            "ai_conclusion": "正常",
            "ai_confidence": 0.9,
        }
        report = parse_ai_report_from_data(data)

        assert report.patient_id == "P1"
        assert report.study_uid == "S1"
        assert report.ai_conclusion == "正常"
        assert report.ai_confidence == 0.9


class TestReportMapper:
    """测试 ReportMapper 类（Task 5: AI报告与影像关联匹配）"""

    def test_map_reports_to_series_empty(self):
        """测试空报告列表和空系列列表"""
        mapper = ReportMapper()
        result = mapper.map_reports_to_series([], {})
        assert result == {}
        stats = mapper.get_stats()
        assert stats.total_reports == 0
        assert stats.paired_count == 0

    def test_map_reports_to_series_no_match(self):
        """测试报告与系列无法匹配"""
        from src.dicom_reader import DicomMetadata, DicomSliceIterator

        # 创建AI报告
        reports = [
            AiReport(patient_id="P1", study_uid="S1", ai_conclusion="正常", ai_confidence=0.95),
            AiReport(patient_id="P2", study_uid="S2", ai_conclusion="正常", ai_confidence=0.90),
        ]

        # 创建不匹配的DICOM系列
        dicom_series = {}

        mapper = ReportMapper()
        result = mapper.map_reports_to_series(reports, dicom_series)

        assert len(result) == 2
        stats = mapper.get_stats()
        assert stats.total_reports == 2
        assert stats.paired_count == 0
        assert stats.unpaired_count == 2

    def test_find_unpaired_reports(self):
        """测试查找未配对报告"""
        mapper = ReportMapper()
        # 空映射
        unpaired = mapper.find_unpaired_reports()
        assert unpaired == []

    def test_get_paired_info(self):
        """测试获取配对信息"""
        report = AiReport(patient_id="P1", study_uid="S1", ai_conclusion="正常", ai_confidence=0.95)
        mapper = ReportMapper()
        mapper.map_reports_to_series([report], {})

        paired = mapper.get_paired_info("S1")
        assert paired is not None
        assert paired.report == report
        assert paired.is_paired is False

    def test_get_paired_info_nonexistent(self):
        """测试获取不存在的配对信息"""
        mapper = ReportMapper()
        paired = mapper.get_paired_info("NONEXISTENT")
        assert paired is None

    def test_get_all_paired(self):
        """测试获取所有配对"""
        reports = [
            AiReport(patient_id="P1", study_uid="S1", ai_conclusion="正常", ai_confidence=0.95),
            AiReport(patient_id="P2", study_uid="S2", ai_conclusion="正常", ai_confidence=0.90),
        ]
        mapper = ReportMapper()
        mapper.map_reports_to_series(reports, {})

        all_paired = mapper.get_all_paired()
        assert all_paired == []

    def test_paired_info_dataclass(self):
        """测试 PairedInfo 数据类"""
        report = AiReport(patient_id="P1", study_uid="S1", ai_conclusion="正常", ai_confidence=0.95)
        paired_info = PairedInfo(report=report, is_paired=True, series_uid="SER1", slice_count=50)

        assert paired_info.report == report
        assert paired_info.is_paired is True
        assert paired_info.series_uid == "SER1"
        assert paired_info.slice_count == 50
        assert paired_info.dicom_metadata is None

    def test_mapping_stats_dataclass(self):
        """测试 MappingStats 数据类"""
        stats = MappingStats(
            total_reports=10,
            paired_count=7,
            unpaired_count=3,
        )

        assert stats.total_reports == 10
        assert stats.paired_count == 7
        assert stats.unpaired_count == 3
        assert stats.paired_reports == []
        assert stats.unpaired_reports == []