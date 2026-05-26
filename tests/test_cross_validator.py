"""交叉验证引擎单元测试"""

import pytest
from src.cross_validator import (
    CrossValidator,
    ValidationResult,
    NORMAL_CONCLUSIONS,
    LOW_CONFIDENCE_THRESHOLD,
    BodyPartCriticality,
    SeverityClassification,
    CRITICAL_BODY_LOCATIONS,
    SECONDARY_BODY_LOCATIONS,
)
from src.ai_report_parser import AiReport
from src.lesion_detector_sim import LesionResult


class TestCrossValidator:
    """CrossValidator 测试类"""

    def test_init_default(self):
        """测试默认初始化"""
        validator = CrossValidator()
        assert validator.normal_conclusions == NORMAL_CONCLUSIONS

    def test_init_custom(self):
        """测试自定义正常结论集合"""
        custom = {"正常", "无异常"}
        validator = CrossValidator(normal_conclusions=custom)
        assert validator.normal_conclusions == custom

    def test_is_normal_conclusion_exact(self):
        """测试精确匹配"""
        validator = CrossValidator()
        assert validator._is_normal_conclusion("未见明显异常") is True
        assert validator._is_normal_conclusion("未见异常") is True
        assert validator._is_normal_conclusion("异常") is False

    def test_is_normal_conclusion_fuzzy(self):
        """测试模糊匹配"""
        validator = CrossValidator()
        assert validator._is_normal_conclusion("影像未见明显异常") is True
        assert validator._is_normal_conclusion("检查未见明确异常") is True

    def test_calculate_severity_high(self):
        """测试严重程度计算 - 高"""
        validator = CrossValidator()

        # 高置信度 >= 0.8
        lesion = LesionResult(
            study_uid="1.2.3",
            series_uid="1.2.3.4",
            slice_index=0,
            lesion_coordinates=[0, 0, 0],
            lesion_type="nodule",
            lesion_confidence=0.85,
            body_location="upper_lung",
            detection_time="2024-01-01T00:00:00",
            is_detected=True,
        )
        assert validator._calculate_severity(lesion) == "high"

    def test_calculate_severity_medium(self):
        """测试严重程度计算 - 中"""
        validator = CrossValidator()

        lesion = LesionResult(
            study_uid="1.2.3",
            series_uid="1.2.3.4",
            slice_index=0,
            lesion_coordinates=[0, 0, 0],
            lesion_type="nodule",
            lesion_confidence=0.6,
            body_location="upper_lung",
            detection_time="2024-01-01T00:00:00",
            is_detected=True,
        )
        assert validator._calculate_severity(lesion) == "medium"

    def test_calculate_severity_low(self):
        """测试严重程度计算 - 低"""
        validator = CrossValidator()

        lesion = LesionResult(
            study_uid="1.2.3",
            series_uid="1.2.3.4",
            slice_index=0,
            lesion_coordinates=[0, 0, 0],
            lesion_type="nodule",
            lesion_confidence=0.3,
            body_location="other",
            detection_time="2024-01-01T00:00:00",
            is_detected=True,
        )
        assert validator._calculate_severity(lesion) == "low"


class TestValidatePair:
    """validate_pair 测试类"""

    def test_normal_with_lesion(self):
        """测试 AI正常但发现病灶"""
        validator = CrossValidator()

        ai_report = AiReport(
            patient_id="P001",
            study_uid="1.2.3",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
        )

        lesion_result = LesionResult(
            study_uid="1.2.3",
            series_uid="1.2.3.4",
            slice_index=5,
            lesion_coordinates=[10.5, -20.3, 50.0],
            lesion_type="nodule",
            lesion_confidence=0.8,
            body_location="upper_lung",
            detection_time="2024-01-01T00:00:00",
            is_detected=True,
        )

        result = validator.validate_pair(ai_report, lesion_result)

        assert result.is_mismatch is True
        assert result.mismatch_type == "normal_with_lesion"
        assert result.severity == "high"
        assert result.lesion_type == "nodule"
        assert result.lesion_confidence == 0.8
        assert result.body_location == "upper_lung"

    def test_abnormal_without_lesion(self):
        """测试 AI异常但未检测到病灶"""
        validator = CrossValidator()

        ai_report = AiReport(
            patient_id="P001",
            study_uid="1.2.3",
            ai_conclusion="发现肿块",
            ai_confidence=0.7,
        )

        lesion_result = LesionResult(
            study_uid="1.2.3",
            series_uid="1.2.3.4",
            slice_index=5,
            lesion_coordinates=[],
            lesion_type="none",
            lesion_confidence=0.0,
            body_location="none",
            detection_time="2024-01-01T00:00:00",
            is_detected=False,
        )

        result = validator.validate_pair(ai_report, lesion_result)

        assert result.is_mismatch is True
        assert result.mismatch_type == "abnormal_without_lesion"
        assert result.severity == "low"

    def test_no_mismatch(self):
        """测试无不一致"""
        validator = CrossValidator()

        ai_report = AiReport(
            patient_id="P001",
            study_uid="1.2.3",
            ai_conclusion="发现肿块",
            ai_confidence=0.8,
        )

        lesion_result = LesionResult(
            study_uid="1.2.3",
            series_uid="1.2.3.4",
            slice_index=5,
            lesion_coordinates=[10, 20, 30],
            lesion_type="mass",
            lesion_confidence=0.75,
            body_location="upper_lung",
            detection_time="2024-01-01T00:00:00",
            is_detected=True,
        )

        result = validator.validate_pair(ai_report, lesion_result)

        assert result.is_mismatch is False
        assert result.mismatch_type == "none"


class TestDetectNormalMismatch:
    """detect_normal_mismatch 测试类"""

    def test_detect_normal_mismatch(self):
        """测试检测正常影像中的病灶"""
        validator = CrossValidator()

        ai_reports = [
            AiReport(
                patient_id="P001",
                study_uid="1.2.3",
                ai_conclusion="未见明显异常",
                ai_confidence=0.95,
            ),
            AiReport(
                patient_id="P002",
                study_uid="1.2.4",
                ai_conclusion="发现肿块",
                ai_confidence=0.8,
            ),
        ]

        lesion_results = [
            LesionResult(
                study_uid="1.2.3",
                series_uid="1.2.3.4",
                slice_index=5,
                lesion_coordinates=[10, 20, 30],
                lesion_type="nodule",
                lesion_confidence=0.8,
                body_location="upper_lung",
                detection_time="2024-01-01T00:00:00",
                is_detected=True,
            ),
            LesionResult(
                study_uid="1.2.4",
                series_uid="1.2.4.4",
                slice_index=3,
                lesion_coordinates=[],
                lesion_type="none",
                lesion_confidence=0.0,
                body_location="none",
                detection_time="2024-01-01T00:00:00",
                is_detected=False,
            ),
        ]

        results = validator.detect_normal_mismatch(ai_reports, lesion_results)

        assert len(results) == 1
        assert results[0].study_uid == "1.2.3"
        assert results[0].is_mismatch is True


class TestValidationResult:
    """ValidationResult 测试类"""

    def test_to_dict(self):
        """测试字典转换"""
        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.8,
            body_location="upper_lung",
            lesion_coordinates=[10, 20, 30],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
            difference_details="AI正常但发现病灶",
            slice_index=5,
        )

        d = result.to_dict()
        assert d["study_uid"] == "1.2.3"
        assert d["patient_id"] == "P001"
        assert d["is_mismatch"] is True
        assert d["severity"] == "high"


class TestFilterFunctions:
    """过滤函数测试类"""

    def test_filter_by_threshold(self):
        """测试按置信度过滤"""
        validator = CrossValidator()

        results = [
            ValidationResult(
                study_uid="1.2.3",
                patient_id="P001",
                ai_conclusion="未见明显异常",
                ai_confidence=0.95,
                lesion_detected=True,
                lesion_type="nodule",
                lesion_confidence=0.8,
                body_location="upper_lung",
                lesion_coordinates=[],
                is_mismatch=True,
                mismatch_type="normal_with_lesion",
                severity="high",
            ),
            ValidationResult(
                study_uid="1.2.4",
                patient_id="P002",
                ai_conclusion="未见明显异常",
                ai_confidence=0.9,
                lesion_detected=True,
                lesion_type="mass",
                lesion_confidence=0.4,
                body_location="lower_lung",
                lesion_coordinates=[],
                is_mismatch=True,
                mismatch_type="normal_with_lesion",
                severity="low",
            ),
        ]

        filtered = validator.filter_by_threshold(results, 0.5)
        assert len(filtered) == 1
        assert filtered[0].study_uid == "1.2.3"

    def test_filter_by_severity(self):
        """测试按严重程度过滤"""
        validator = CrossValidator()

        results = [
            ValidationResult(
                study_uid="1.2.3",
                patient_id="P001",
                ai_conclusion="未见明显异常",
                ai_confidence=0.95,
                lesion_detected=True,
                lesion_type="nodule",
                lesion_confidence=0.8,
                body_location="upper_lung",
                lesion_coordinates=[],
                is_mismatch=True,
                mismatch_type="normal_with_lesion",
                severity="high",
            ),
            ValidationResult(
                study_uid="1.2.4",
                patient_id="P002",
                ai_conclusion="未见明显异常",
                ai_confidence=0.9,
                lesion_detected=True,
                lesion_type="mass",
                lesion_confidence=0.4,
                body_location="lower_lung",
                lesion_coordinates=[],
                is_mismatch=True,
                mismatch_type="normal_with_lesion",
                severity="low",
            ),
        ]

        filtered = validator.filter_by_severity(results, "high")
        assert len(filtered) == 1
        assert filtered[0].study_uid == "1.2.3"


class TestGetMismatchStats:
    """get_mismatch_stats 测试类"""

    def test_get_mismatch_stats(self):
        """测试差异统计"""
        validator = CrossValidator()

        results = [
            ValidationResult(
                study_uid="1.2.3",
                patient_id="P001",
                ai_conclusion="未见明显异常",
                ai_confidence=0.95,
                lesion_detected=True,
                lesion_type="nodule",
                lesion_confidence=0.8,
                body_location="upper_lung",
                lesion_coordinates=[],
                is_mismatch=True,
                mismatch_type="normal_with_lesion",
                severity="high",
            ),
            ValidationResult(
                study_uid="1.2.4",
                patient_id="P002",
                ai_conclusion="发现肿块",
                ai_confidence=0.7,
                lesion_detected=False,
                lesion_type="none",
                lesion_confidence=0.0,
                body_location="none",
                lesion_coordinates=[],
                is_mismatch=True,
                mismatch_type="abnormal_without_lesion",
                severity="low",
            ),
        ]

        stats = validator.get_mismatch_stats(results)

        assert stats["total_mismatches"] == 2
        assert stats["normal_with_lesion"] == 1
        assert stats["abnormal_without_lesion"] == 1
        assert stats["high_severity"] == 1
        assert stats["low_severity"] == 1


class TestClassifyDifferenceSeverity:
    """classify_difference_severity 测试类"""

    def test_classify_high_severity(self):
        """测试高严重程度分类 - 肺部高置信度病灶"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.85,
            body_location="upper_lung",
            lesion_coordinates=[10, 20, 30],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )

        severity_class = validator.classify_difference_severity(result)

        assert severity_class.severity == "high"
        assert severity_class.confidence_level == "high"
        assert severity_class.overall_score >= 0.7

    def test_classify_medium_severity(self):
        """测试中等严重程度分类"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.9,
            lesion_detected=True,
            lesion_type="mass",
            lesion_confidence=0.55,
            body_location="lower_lung",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="medium",
        )

        severity_class = validator.classify_difference_severity(result)

        assert severity_class.severity == "medium"
        assert 0.4 <= severity_class.overall_score < 0.7

    def test_classify_low_severity(self):
        """测试低严重程度分类"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.85,
            lesion_detected=True,
            lesion_type="shadow",
            lesion_confidence=0.35,
            body_location="other",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="low",
        )

        severity_class = validator.classify_difference_severity(result)

        assert severity_class.severity == "low"
        assert severity_class.overall_score < 0.4

    def test_classify_low_ai_confidence_penalty(self):
        """测试AI低置信度惩罚因子 - AI低置信度时综合分数更高（表示需更多关注）"""
        validator = CrossValidator()

        # AI低置信度 + 相同病灶置信度 → 综合分数更高（AI不确定时更需人工复核）
        result_low_ai = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.3,  # 低AI置信度
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.8,
            body_location="upper_lung",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )

        result_high_ai = ValidationResult(
            study_uid="1.2.4",
            patient_id="P002",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,  # 高AI置信度
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.8,
            body_location="upper_lung",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )

        class_low = validator.classify_difference_severity(result_low_ai)
        class_high = validator.classify_difference_severity(result_high_ai)

        # AI低置信度时综合分数更高（需更多人工关注）
        assert class_low.overall_score > class_high.overall_score


class TestAnnotateBodypartCriticality:
    """annotate_bodypart_criticality 测试类"""

    def test_critical_location(self):
        """测试关键部位标注"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.8,
            body_location="upper_lung",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )

        criticality = validator.annotate_bodypart_criticality(result)

        assert criticality.is_critical is True
        assert criticality.criticality_level == "critical"
        assert "upper_lung" in criticality.annotation

    def test_secondary_location(self):
        """测试次关键部位标注"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=True,
            lesion_type="mass",
            lesion_confidence=0.6,
            body_location="stomach",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="medium",
        )

        criticality = validator.annotate_bodypart_criticality(result)

        assert criticality.is_critical is False
        assert criticality.criticality_level == "secondary"

    def test_general_location(self):
        """测试一般部位标注"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=True,
            lesion_type="shadow",
            lesion_confidence=0.4,
            body_location="limb",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="low",
        )

        criticality = validator.annotate_bodypart_criticality(result)

        assert criticality.is_critical is False
        assert criticality.criticality_level == "general"


class TestGenerateDifferenceNarrative:
    """generate_difference_narrative 测试类"""

    def test_narrative_format(self):
        """测试差异叙事格式"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.85,
            body_location="upper_lung",
            lesion_coordinates=[10, 20, 30],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )

        narrative = validator.generate_difference_narrative(result)

        assert "P001" in narrative
        assert "1.2.3" in narrative
        assert "未见明显异常" in narrative
        assert "nodule" in narrative
        assert "upper_lung" in narrative

    def test_narrative_recommendation_high(self):
        """测试高严重程度的复核建议"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.9,
            body_location="liver",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )

        narrative = validator.generate_difference_narrative(result)

        assert "立即人工复核" in narrative or "优先" in narrative

    def test_narrative_recommendation_low(self):
        """测试低严重程度的复核建议"""
        validator = CrossValidator()

        result = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.9,
            lesion_detected=True,
            lesion_type="shadow",
            lesion_confidence=0.3,
            body_location="limb",
            lesion_coordinates=[],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="low",
        )

        narrative = validator.generate_difference_narrative(result)

        assert "常规记录" in narrative or "定期跟踪" in narrative


class TestCalculateBodyPartScore:
    """_calculate_body_part_score 测试类"""

    def test_critical_locations(self):
        """测试关键部位得分"""
        validator = CrossValidator()

        for location in CRITICAL_BODY_LOCATIONS:
            score = validator._calculate_body_part_score(location)
            assert score == 1.0, f"Expected 1.0 for {location}"

    def test_secondary_locations(self):
        """测试次关键部位得分"""
        validator = CrossValidator()

        for location in SECONDARY_BODY_LOCATIONS:
            score = validator._calculate_body_part_score(location)
            assert score == 0.6, f"Expected 0.6 for {location}"

    def test_general_location(self):
        """测试一般部位得分"""
        validator = CrossValidator()

        score = validator._calculate_body_part_score("other")
        assert score == 0.3

    def test_none_location(self):
        """测试无效部位得分"""
        validator = CrossValidator()

        score = validator._calculate_body_part_score("none")
        assert score == 0.0

        score = validator._calculate_body_part_score("")
        assert score == 0.0

        score = validator._calculate_body_part_score(None)
        assert score == 0.0