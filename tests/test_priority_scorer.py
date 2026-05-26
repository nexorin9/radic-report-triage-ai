"""优先级评分器单元测试"""

import pytest
from src.priority_scorer import (
    PriorityScorer,
    PriorityLevel,
    get_bodypart_weight,
    assign_tier,
    CRITICAL_BODYPARTS,
    SECONDARY_BODYPARTS,
)
from src.cross_validator import ValidationResult


class TestGetBodypartWeight:
    """测试 get_bodypart_weight 函数"""

    def test_critical_bodyparts(self):
        """关键部位应返回 1.0"""
        for part in CRITICAL_BODYPARTS:
            assert get_bodypart_weight(part) == 1.0

    def test_secondary_bodyparts(self):
        """次关键部位应返回对应权重"""
        assert get_bodypart_weight("stomach") == 0.7
        assert get_bodypart_weight("intestine") == 0.7
        assert get_bodypart_weight("heart") == 0.8

    def test_general_bodyparts(self):
        """一般部位应返回较低权重"""
        assert get_bodypart_weight("other") == 0.3
        assert get_bodypart_weight("none") == 0.0

    def test_empty_input(self):
        """空输入应返回 0.0"""
        assert get_bodypart_weight("") == 0.0
        assert get_bodypart_weight(None) == 0.0  # type: ignore

    def test_unknown_bodypart(self):
        """未知部位应返回 0.5"""
        assert get_bodypart_weight("unknown_part") == 0.5
        assert get_bodypart_weight("foot") == 0.5


class TestAssignTier:
    """测试 assign_tier 函数"""

    def test_red_tier_high_score(self):
        """高分数应映射到红色等级"""
        assert assign_tier(1.0) == ("red", "高优先级")
        assert assign_tier(0.9) == ("red", "高优先级")
        assert assign_tier(0.7) == ("red", "高优先级")

    def test_yellow_tier_medium_score(self):
        """中等分数应映射到黄色等级"""
        assert assign_tier(0.69) == ("yellow", "中优先级")
        assert assign_tier(0.5) == ("yellow", "中优先级")
        assert assign_tier(0.4) == ("yellow", "中优先级")

    def test_green_tier_low_score(self):
        """低分数应映射到绿色等级"""
        assert assign_tier(0.39) == ("green", "低优先级")
        assert assign_tier(0.2) == ("green", "低优先级")
        assert assign_tier(0.0) == ("green", "低优先级")


class TestPriorityLevel:
    """测试 PriorityLevel 数据类"""

    def test_to_dict(self):
        """测试转换为字典格式"""
        level = PriorityLevel(
            score=0.75,
            tier="red",
            tier_label="高优先级",
            bodypart_weight=1.0,
            lesion_confidence_score=0.8,
            ai_confidence_penalty=0.1,
            factors=["高置信度病灶", "关键部位"],
            reasoning="测试理由",
        )
        d = level.to_dict()
        assert d["score"] == 0.75
        assert d["tier"] == "red"
        assert d["tier_label"] == "高优先级"
        assert "高置信度病灶" in d["factors"]


class TestPriorityScorer:
    """测试 PriorityScorer 类"""

    def test_initialization(self):
        """测试默认初始化"""
        scorer = PriorityScorer()
        assert scorer.lesion_weight == 0.5
        assert scorer.bodypart_weight == 0.3
        assert scorer.ai_penalty_weight == 0.2

    def test_custom_weights(self):
        """测试自定义权重"""
        scorer = PriorityScorer(
            lesion_weight=0.6,
            bodypart_weight=0.25,
            ai_penalty_weight=0.15,
        )
        assert scorer.lesion_weight == 0.6
        assert scorer.bodypart_weight == 0.25
        assert scorer.ai_penalty_weight == 0.15

    def test_calculate_non_mismatch(self):
        """测试非不一致结果的评分"""
        scorer = PriorityScorer()
        validation = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=False,
            lesion_type="none",
            lesion_confidence=0.0,
            body_location="none",
            lesion_coordinates=[],
            is_mismatch=False,
            mismatch_type="none",
            severity="none",
        )
        priority = scorer.calculate(validation)
        assert priority.score == 0.0
        assert priority.tier == "green"
        assert "非不一致结果" in priority.reasoning

    def test_calculate_high_confidence_critical(self):
        """测试高置信度病灶在关键部位的评分"""
        scorer = PriorityScorer()
        validation = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.9,
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.85,
            body_location="upper_lung",
            lesion_coordinates=[10, 20, 30],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )
        priority = scorer.calculate(validation)
        assert priority.score > 0.7
        assert priority.tier == "red"
        assert "高置信度病灶" in priority.factors
        assert "关键部位" in priority.factors

    def test_calculate_low_confidence_general(self):
        """测试低置信度病灶在一般部位的评分"""
        scorer = PriorityScorer()
        validation = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.4,  # AI低置信度
            lesion_detected=True,
            lesion_type="cyst",
            lesion_confidence=0.4,
            body_location="other",
            lesion_coordinates=[5, 10, 15],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="low",
        )
        priority = scorer.calculate(validation)
        assert priority.score < 0.5
        assert priority.tier in ["yellow", "green"]

    def test_calculate_batch(self):
        """测试批量评分"""
        scorer = PriorityScorer()
        validations = [
            ValidationResult(
                study_uid=f"1.2.{i}",
                patient_id=f"P{i:03d}",
                ai_conclusion="未见明显异常",
                ai_confidence=0.3,  # Very low AI confidence for higher penalty
                lesion_detected=True,
                lesion_type="nodule",
                lesion_confidence=0.9,  # Very high lesion confidence
                body_location="upper_lung",  # Critical location
                lesion_coordinates=[i, i*2, i*3],
                is_mismatch=True,
                mismatch_type="normal_with_lesion",
                severity="high",
            )
            for i in range(5)
        ]
        priorities = scorer.calculate_batch(validations)
        assert len(priorities) == 5
        # With very high lesion confidence + critical location, should be at least yellow
        assert all(p.tier in ["red", "yellow"] for p in priorities)

    def test_filter_by_tier(self):
        """测试按等级筛选"""
        scorer = PriorityScorer()
        priorities = [
            PriorityLevel(
                score=0.8, tier="red", tier_label="高优先级",
                bodypart_weight=1.0, lesion_confidence_score=0.8,
                ai_confidence_penalty=0.1, factors=[], reasoning="",
            ),
            PriorityLevel(
                score=0.5, tier="yellow", tier_label="中优先级",
                bodypart_weight=0.5, lesion_confidence_score=0.5,
                ai_confidence_penalty=0.2, factors=[], reasoning="",
            ),
            PriorityLevel(
                score=0.2, tier="green", tier_label="低优先级",
                bodypart_weight=0.3, lesion_confidence_score=0.3,
                ai_confidence_penalty=0.1, factors=[], reasoning="",
            ),
        ]
        red_priorities = scorer.filter_by_tier(priorities, "red")
        assert len(red_priorities) == 1
        assert red_priorities[0].tier == "red"

    def test_get_stats(self):
        """测试统计信息"""
        scorer = PriorityScorer()
        priorities = [
            PriorityLevel(
                score=0.8, tier="red", tier_label="高优先级",
                bodypart_weight=1.0, lesion_confidence_score=0.8,
                ai_confidence_penalty=0.1, factors=[], reasoning="",
            ),
            PriorityLevel(
                score=0.8, tier="red", tier_label="高优先级",
                bodypart_weight=1.0, lesion_confidence_score=0.8,
                ai_confidence_penalty=0.1, factors=[], reasoning="",
            ),
            PriorityLevel(
                score=0.5, tier="yellow", tier_label="中优先级",
                bodypart_weight=0.5, lesion_confidence_score=0.5,
                ai_confidence_penalty=0.2, factors=[], reasoning="",
            ),
        ]
        stats = scorer.get_stats(priorities)
        assert stats["total"] == 3
        assert stats["red"] == 2
        assert stats["yellow"] == 1
        assert stats["green"] == 0
        assert stats["avg_score"] > 0

    def test_ai_confidence_penalty(self):
        """测试 AI 低置信度惩罚"""
        scorer = PriorityScorer()
        # AI高置信度，惩罚小
        validation_high = ValidationResult(
            study_uid="1.2.3",
            patient_id="P001",
            ai_conclusion="未见明显异常",
            ai_confidence=0.95,
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.7,
            body_location="upper_lung",
            lesion_coordinates=[10, 20, 30],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )
        priority_high = scorer.calculate(validation_high)

        # AI低置信度，惩罚大
        validation_low = ValidationResult(
            study_uid="1.2.4",
            patient_id="P002",
            ai_conclusion="未见明显异常",
            ai_confidence=0.4,
            lesion_detected=True,
            lesion_type="nodule",
            lesion_confidence=0.7,
            body_location="upper_lung",
            lesion_coordinates=[10, 20, 30],
            is_mismatch=True,
            mismatch_type="normal_with_lesion",
            severity="high",
        )
        priority_low = scorer.calculate(validation_low)

        # 低置信度AI的惩罚应该更大
        assert priority_low.ai_confidence_penalty > priority_high.ai_confidence_penalty
        # 最终分数应该更低
        assert priority_low.score < priority_high.score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])