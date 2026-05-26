"""工单生成器单元测试"""

import json
import tempfile
from pathlib import Path
from src.workorder_generator import (
    WorkorderGenerator,
    Workorder,
    generate_workorder,
    save_workorders_to_json,
    AuditLogger,
    append_to_ledger,
    generate_ledger_summary,
    get_ledger_stats,
)
from src.cross_validator import ValidationResult
from src.priority_scorer import PriorityLevel


def create_mock_validation_result(
    study_uid: str = "1.2.3.4.5",
    patient_id: str = "P001",
    is_mismatch: bool = True,
) -> ValidationResult:
    """创建模拟交叉验证结果"""
    return ValidationResult(
        study_uid=study_uid,
        patient_id=patient_id,
        ai_conclusion="未见明显异常",
        ai_confidence=0.3,
        lesion_detected=True,
        lesion_type="nodule",
        lesion_confidence=0.85,
        body_location="upper_lung",
        lesion_coordinates=[[10, 20, 30]],
        is_mismatch=is_mismatch,
        mismatch_type="normal_with_lesion",
        severity="high",
        difference_details="AI报告结论「未见明显异常」，但影像发现nodule，位于upper_lung",
        slice_index=1,
    )


def create_mock_priority(
    score: float = 0.75,
    tier: str = "red",
) -> PriorityLevel:
    """创建模拟优先级评分"""
    return PriorityLevel(
        score=score,
        tier=tier,
        tier_label="高优先级",
        bodypart_weight=1.0,
        lesion_confidence_score=0.85,
        ai_confidence_penalty=0.14,
        factors=["高置信度病灶", "关键部位", "AI低置信度"],
        reasoning="病灶置信度 0.85 × 0.5 = 0.425; ...",
    )


class TestWorkorder:
    """Workorder 数据类测试"""

    def test_workorder_to_dict(self):
        """测试 Workorder.to_dict()"""
        workorder = Workorder(
            workorder_id="WO_20260527_120000_00001",
            patient_id="P001",
            study_uid="1.2.3.4.5",
            ai_conclusion="未见明显异常",
            ai_confidence=0.3,
            lesion_summary="AI报告「未见明显异常」，影像发现nodule",
            lesion_type="nodule",
            body_location="upper_lung",
            priority_score=0.75,
            priority_tier="red",
            priority_label="高优先级",
            severity="high",
            mismatch_type="normal_with_lesion",
            created_at="2026-05-27T12:00:00",
            status="pending",
            reviewer_notes="",
        )

        result = workorder.to_dict()

        assert result["workorder_id"] == "WO_20260527_120000_00001"
        assert result["patient_id"] == "P001"
        assert result["study_uid"] == "1.2.3.4.5"
        assert result["ai_conclusion"] == "未见明显异常"
        assert result["ai_confidence"] == 0.3
        assert result["priority_score"] == 0.75
        assert result["priority_tier"] == "red"
        assert result["status"] == "pending"


class TestWorkorderGenerator:
    """WorkorderGenerator 类测试"""

    def test_init(self):
        """测试初始化"""
        generator = WorkorderGenerator()
        assert generator._workorder_count == 0
        assert len(generator._generated_ids) == 0

    def test_generate(self):
        """测试生成单个工单"""
        generator = WorkorderGenerator()
        vr = create_mock_validation_result()
        priority = create_mock_priority()

        workorder = generator.generate(vr, priority)

        assert workorder.patient_id == "P001"
        assert workorder.study_uid == "1.2.3.4.5"
        assert workorder.ai_conclusion == "未见明显异常"
        assert workorder.lesion_type == "nodule"
        assert workorder.body_location == "upper_lung"
        assert workorder.priority_score == 0.75
        assert workorder.priority_tier == "red"
        assert workorder.status == "pending"
        assert workorder.workorder_id.startswith("WO_")

    def test_generate_batch(self):
        """测试批量生成工单"""
        generator = WorkorderGenerator()

        vr1 = create_mock_validation_result(study_uid="1.2.3.4.5", patient_id="P001")
        vr2 = create_mock_validation_result(study_uid="1.2.3.4.6", patient_id="P002")
        vr3 = create_mock_validation_result(study_uid="1.2.3.4.7", patient_id="P003")

        priority1 = create_mock_priority(score=0.75, tier="red")
        priority2 = create_mock_priority(score=0.45, tier="yellow")
        priority3 = create_mock_priority(score=0.20, tier="green")

        validation_results = [vr1, vr2, vr3]
        priorities = [priority1, priority2, priority3]

        workorders = generator.generate_batch(validation_results, priorities)

        assert len(workorders) == 3
        # 验证按优先级排序（降序）
        assert workorders[0].priority_score >= workorders[1].priority_score
        assert workorders[1].priority_score >= workorders[2].priority_score

    def test_generate_batch_deduplication(self):
        """测试批量生成去重"""
        generator = WorkorderGenerator()

        # 同一 study_uid 的重复数据
        vr1 = create_mock_validation_result(study_uid="1.2.3.4.5", patient_id="P001")
        vr2 = create_mock_validation_result(study_uid="1.2.3.4.5", patient_id="P001")  # 重复

        priority1 = create_mock_priority(score=0.75, tier="red")
        priority2 = create_mock_priority(score=0.45, tier="yellow")

        workorders = generator.generate_batch([vr1, vr2], [priority1, priority2])

        # 应当去重，只保留1个
        assert len(workorders) == 1

    def test_generate_batch_skips_non_mismatch(self):
        """测试批量生成跳过非不一致结果"""
        generator = WorkorderGenerator()

        vr1 = create_mock_validation_result(is_mismatch=False)
        vr2 = create_mock_validation_result(is_mismatch=True)

        priority1 = create_mock_priority(score=0.0, tier="green")
        priority2 = create_mock_priority(score=0.75, tier="red")

        workorders = generator.generate_batch([vr1, vr2], [priority1, priority2])

        # 应当只保留不一致的
        assert len(workorders) == 1

    def test_generate_workorder_id_uniqueness(self):
        """测试工单ID唯一性"""
        generator = WorkorderGenerator()
        vr = create_mock_validation_result()
        priority = create_mock_priority()

        wo1 = generator.generate(vr, priority)
        wo2 = generator.generate(vr, priority)

        assert wo1.workorder_id != wo2.workorder_id

    def test_save_to_json(self, tmp_path):
        """测试保存为JSON"""
        generator = WorkorderGenerator()
        vr = create_mock_validation_result()
        priority = create_mock_priority()

        workorder = generator.generate(vr, priority)
        output_path = tmp_path / "workorders.json"

        result = generator.save_to_json([workorder], str(output_path))

        assert result is True
        assert output_path.exists()

        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["total"] == 1
        assert len(data["workorders"]) == 1
        assert data["workorders"][0]["patient_id"] == "P001"

    def test_save_batch_to_jsonl(self, tmp_path):
        """测试保存为JSONL"""
        generator = WorkorderGenerator()
        vr1 = create_mock_validation_result(study_uid="1.2.3.4.5")
        vr2 = create_mock_validation_result(study_uid="1.2.3.4.6")

        priority1 = create_mock_priority(score=0.75)
        priority2 = create_mock_priority(score=0.45)

        workorders = generator.generate_batch([vr1, vr2], [priority1, priority2])
        output_path = tmp_path / "workorders.jsonl"

        result = generator.save_batch_to_jsonl(workorders, str(output_path))

        assert result is True
        assert output_path.exists()

        with open(output_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        assert len(lines) == 2
        data = json.loads(lines[0])
        assert data["patient_id"] == "P001"


class TestConvenienceFunctions:
    """便捷函数测试"""

    def test_generate_workorder(self):
        """测试便捷函数 generate_workorder"""
        vr = create_mock_validation_result()
        priority = create_mock_priority()

        workorder = generate_workorder(vr, priority)

        assert workorder.patient_id == "P001"
        assert workorder.priority_score == 0.75

    def test_save_workorders_to_json(self, tmp_path):
        """测试便捷函数 save_workorders_to_json"""
        vr = create_mock_validation_result()
        priority = create_mock_priority()

        workorder = generate_workorder(vr, priority)
        output_path = tmp_path / "workorders.json"

        result = save_workorders_to_json([workorder], str(output_path))

        assert result is True
        assert output_path.exists()


class TestEdgeCases:
    """边界情况测试"""

    def test_empty_batch(self):
        """测试空批量生成"""
        generator = WorkorderGenerator()
        workorders = generator.generate_batch([], [])
        assert len(workorders) == 0

    def test_mismatched_lengths(self):
        """测试不匹配的长度"""
        generator = WorkorderGenerator()
        vr = create_mock_validation_result()
        priority = create_mock_priority()

        # 传入不同长度的列表
        workorders = generator.generate_batch([vr], [priority, priority])
        assert len(workorders) == 1

    def test_lesion_summary_generation(self):
        """测试病灶摘要生成"""
        generator = WorkorderGenerator()
        vr = create_mock_validation_result()

        summary = generator._generate_lesion_summary(vr)

        assert "未见明显异常" in summary
        assert "nodule" in summary
        assert "upper_lung" in summary

    def test_workorder_status_default(self):
        """测试工单状态默认值"""
        generator = WorkorderGenerator()
        vr = create_mock_validation_result()
        priority = create_mock_priority()

        workorder = generator.generate(vr, priority)

        assert workorder.status == "pending"
        assert workorder.reviewer_notes == ""


class TestAuditLogger:
    """AuditLogger 差异台账测试"""

    def test_log_difference(self):
        """测试记录差异到台账"""
        logger = AuditLogger()
        vr = create_mock_validation_result()
        priority = create_mock_priority()
        generator = WorkorderGenerator()
        workorder = generator.generate(vr, priority)

        entry = logger.log_difference(vr, workorder)

        assert entry["workorder_id"] == workorder.workorder_id
        assert entry["study_uid"] == vr.study_uid
        assert entry["patient_id"] == vr.patient_id
        assert entry["priority_tier"] == "red"
        assert "logged_at" in entry

    def test_append_to_ledger(self, tmp_path):
        """测试追加到台账文件"""
        logger = AuditLogger()
        vr = create_mock_validation_result()
        priority = create_mock_priority()
        generator = WorkorderGenerator()
        workorder = generator.generate(vr, priority)

        entry = logger.log_difference(vr, workorder)
        ledger_path = tmp_path / "ledger.jsonl"

        result = logger.append_to_ledger(entry, str(ledger_path))

        assert result is True
        assert ledger_path.exists()

    def test_generate_ledger_summary(self, tmp_path):
        """测试生成台账汇总"""
        logger = AuditLogger()
        vr1 = create_mock_validation_result(study_uid="1.2.3.4.5", patient_id="P001")
        vr2 = create_mock_validation_result(study_uid="1.2.3.4.6", patient_id="P002")
        priority1 = create_mock_priority(score=0.75, tier="red")
        priority2 = create_mock_priority(score=0.45, tier="yellow")
        generator = WorkorderGenerator()
        wo1 = generator.generate(vr1, priority1)
        wo2 = generator.generate(vr2, priority2)

        entry1 = logger.log_difference(vr1, wo1)
        entry2 = logger.log_difference(vr2, wo2)
        ledger_path = tmp_path / "ledger.jsonl"
        logger.append_to_ledger(entry1, str(ledger_path))
        logger.append_to_ledger(entry2, str(ledger_path))

        summary = logger.generate_ledger_summary(str(ledger_path))

        assert summary["total"] == 2
        assert summary["by_tier"]["red"] == 1
        assert summary["by_tier"]["yellow"] == 1

    def test_export_to_csv(self, tmp_path):
        """测试导出CSV"""
        logger = AuditLogger()
        vr = create_mock_validation_result()
        priority = create_mock_priority()
        generator = WorkorderGenerator()
        workorder = generator.generate(vr, priority)

        csv_path = tmp_path / "workorders.csv"
        result = logger.export_to_csv([workorder], str(csv_path))

        assert result is True
        assert csv_path.exists()

    def test_get_ledger_stats(self, tmp_path):
        """测试台账统计"""
        logger = AuditLogger()
        vr = create_mock_validation_result()
        priority = create_mock_priority(score=0.75, tier="red")
        generator = WorkorderGenerator()
        workorder = generator.generate(vr, priority)

        entry = logger.log_difference(vr, workorder)
        ledger_path = tmp_path / "ledger.jsonl"
        logger.append_to_ledger(entry, str(ledger_path))

        stats = logger.get_ledger_stats(str(ledger_path))

        assert stats["total"] == 1
        assert stats["high_priority_count"] == 1
        assert stats["exists"] is True

    def test_read_ledger(self, tmp_path):
        """测试读取台账"""
        logger = AuditLogger()
        vr = create_mock_validation_result()
        priority = create_mock_priority()
        generator = WorkorderGenerator()
        workorder = generator.generate(vr, priority)

        entry = logger.log_difference(vr, workorder)
        ledger_path = tmp_path / "ledger.jsonl"
        logger.append_to_ledger(entry, str(ledger_path))

        entries = logger.read_ledger(str(ledger_path))

        assert len(entries) == 1
        assert entries[0]["workorder_id"] == workorder.workorder_id


class TestLedgerConvenienceFunctions:
    """台账便捷函数测试"""

    def test_append_to_ledger(self, tmp_path):
        """测试便捷函数 append_to_ledger"""
        vr = create_mock_validation_result()
        priority = create_mock_priority()
        generator = WorkorderGenerator()
        workorder = generator.generate(vr, priority)

        entry = {
            "workorder_id": workorder.workorder_id,
            "study_uid": vr.study_uid,
            "patient_id": vr.patient_id,
            "ai_conclusion": vr.ai_conclusion,
            "lesion_summary": workorder.lesion_summary,
            "priority_tier": workorder.priority_tier,
            "severity": vr.severity,
            "mismatch_type": vr.mismatch_type,
            "logged_at": "2026-05-27T12:00:00",
            "validation_details": {},
        }
        ledger_path = tmp_path / "ledger.jsonl"

        result = append_to_ledger(entry, str(ledger_path))

        assert result is True
        assert Path(ledger_path).exists()

    def test_generate_ledger_summary_empty(self, tmp_path):
        """测试汇总空台账"""
        ledger_path = tmp_path / "empty_ledger.jsonl"
        summary = generate_ledger_summary(str(ledger_path))

        assert summary["total"] == 0

    def test_get_ledger_stats(self, tmp_path):
        """测试便捷函数 get_ledger_stats"""
        ledger_path = tmp_path / "stats_ledger.jsonl"
        stats = get_ledger_stats(str(ledger_path))

        assert stats["exists"] is False