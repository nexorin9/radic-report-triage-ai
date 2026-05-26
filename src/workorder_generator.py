"""工单生成器 - 根据优先级评分生成待复核工单，输出JSON格式。

提供：
- WorkorderGenerator：工单生成核心类
- Workorder：工单数据结构
- generate_batch：批量生成工单队列
- save_to_json：保存为JSON格式
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.cross_validator import ValidationResult
    from src.priority_scorer import PriorityLevel


@dataclass
class Workorder:
    """待复核工单数据结构"""
    workorder_id: str  # 工单ID（格式：WO_YYYYMMDD_HHMMSS_XXXXX）
    patient_id: str  # 患者ID
    study_uid: str  # 检查UID
    ai_conclusion: str  # AI结论文本
    ai_confidence: float  # AI置信度
    lesion_summary: str  # 病灶摘要
    lesion_type: str  # 病灶类型
    body_location: str  # 部位
    priority_score: float  # 优先级分数 [0, 1]
    priority_tier: str  # 优先级等级：red/yellow/green
    priority_label: str  # 优先级标签
    severity: str  # 严重程度
    mismatch_type: str  # 不一致类型
    created_at: str  # 创建时间 ISO格式
    status: str = "pending"  # 状态：pending/reviewed/accepted/rejected
    reviewer_notes: str = ""  # 复核备注

    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            "workorder_id": self.workorder_id,
            "patient_id": self.patient_id,
            "study_uid": self.study_uid,
            "ai_conclusion": self.ai_conclusion,
            "ai_confidence": self.ai_confidence,
            "lesion_summary": self.lesion_summary,
            "lesion_type": self.lesion_type,
            "body_location": self.body_location,
            "priority_score": self.priority_score,
            "priority_tier": self.priority_tier,
            "priority_label": self.priority_label,
            "severity": self.severity,
            "mismatch_type": self.mismatch_type,
            "created_at": self.created_at,
            "status": self.status,
            "reviewer_notes": self.reviewer_notes,
        }


class WorkorderGenerator:
    """工单生成器：根据优先级评分生成待复核工单"""

    def __init__(self):
        """初始化工单生成器"""
        self._generated_ids: set[str] = set()
        self._workorder_count: int = 0
        logger.info("工单生成器初始化")

    def generate(
        self,
        validation_result: "ValidationResult",
        priority: "PriorityLevel",
    ) -> Workorder:
        """生成单个工单

        Args:
            validation_result: 交叉验证结果
            priority: 优先级评分结果

        Returns:
            Workorder 工单对象
        """
        # 生成工单ID
        workorder_id = self._generate_workorder_id()

        # 构建病灶摘要
        lesion_summary = self._generate_lesion_summary(validation_result)

        workorder = Workorder(
            workorder_id=workorder_id,
            patient_id=validation_result.patient_id,
            study_uid=validation_result.study_uid,
            ai_conclusion=validation_result.ai_conclusion,
            ai_confidence=validation_result.ai_confidence,
            lesion_summary=lesion_summary,
            lesion_type=validation_result.lesion_type,
            body_location=validation_result.body_location,
            priority_score=priority.score,
            priority_tier=priority.tier,
            priority_label=priority.tier_label,
            severity=validation_result.severity,
            mismatch_type=validation_result.mismatch_type,
            created_at=datetime.now().isoformat(),
            status="pending",
            reviewer_notes="",
        )

        logger.debug(f"生成工单: {workorder_id}, 患者: {workorder.patient_id}, 优先级: {priority.tier}")
        return workorder

    def generate_batch(
        self,
        validation_results: list["ValidationResult"],
        priorities: list["PriorityLevel"],
    ) -> list[Workorder]:
        """批量生成工单队列

        Args:
            validation_results: 交叉验证结果列表
            priorities: 优先级评分结果列表（与validation_results一一对应）

        Returns:
            Workorder 列表（去重后）
        """
        if len(validation_results) != len(priorities):
            logger.warning(
                f"validation_results 数量 ({len(validation_results)}) 与 "
                f"priorities 数量 ({len(priorities)}) 不一致"
            )
            # 以较少者为准
            min_len = min(len(validation_results), len(priorities))
            validation_results = validation_results[:min_len]
            priorities = priorities[:min_len]

        # 用于去重：已处理的 study_uid
        processed_study_uids: set[str] = set()
        workorders: list[Workorder] = []

        for vr, priority in zip(validation_results, priorities):
            # 跳过非不一致结果
            if not vr.is_mismatch:
                continue

            # 去重：同一 study_uid 不重复生成
            if vr.study_uid in processed_study_uids:
                logger.debug(f"跳过重复工单: {vr.study_uid}")
                continue

            workorder = self.generate(vr, priority)
            workorders.append(workorder)
            processed_study_uids.add(vr.study_uid)

        # 按优先级分数降序排序
        workorders.sort(key=lambda w: w.priority_score, reverse=True)

        logger.info(f"批量生成工单完成: {len(workorders)} 个（去重后）")
        return workorders

    def save_to_json(self, workorders: list[Workorder], output_path: str) -> bool:
        """保存工单列表为JSON

        Args:
            workorders: Workorder 列表
            output_path: 输出文件路径

        Returns:
            是否保存成功
        """
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            data = {
                "workorders": [wo.to_dict() for wo in workorders],
                "total": len(workorders),
                "generated_at": datetime.now().isoformat(),
            }

            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            logger.info(f"工单已保存至: {output_path}")
            return True
        except Exception as e:
            logger.error(f"保存工单失败: {e}")
            return False

    def save_batch_to_jsonl(
        self,
        workorders: list[Workorder],
        output_path: str,
    ) -> bool:
        """追加工单列表为JSONL格式（用于差异台账）

        Args:
            workorders: Workorder 列表
            output_path: 输出文件路径

        Returns:
            是否保存成功
        """
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(output_file, "a", encoding="utf-8") as f:
                for wo in workorders:
                    f.write(json.dumps(wo.to_dict(), ensure_ascii=False) + "\n")

            logger.info(f"工单已追加至JSONL: {output_path}")
            return True
        except Exception as e:
            logger.error(f"保存工单到JSONL失败: {e}")
            return False

    def _generate_workorder_id(self) -> str:
        """生成唯一工单ID

        Returns:
            工单ID 格式：WO_YYYYMMDD_HHMMSS_XXXXX
        """
        self._workorder_count += 1
        now = datetime.now()
        date_str = now.strftime("%Y%m%d")
        time_str = now.strftime("%H%M%S")
        return f"WO_{date_str}_{time_str}_{self._workorder_count:05d}"

    def _generate_lesion_summary(self, validation_result: "ValidationResult") -> str:
        """生成病灶摘要文本

        Args:
            validation_result: 交叉验证结果

        Returns:
            病灶摘要文本
        """
        if not validation_result.is_mismatch:
            return "无不一致"

        if validation_result.mismatch_type == "normal_with_lesion":
            return (
                f"AI报告「{validation_result.ai_conclusion}」（置信度 {validation_result.ai_confidence:.2f}），"
                f"影像发现{validation_result.lesion_type}，"
                f"位于{validation_result.body_location}，"
                f"置信度{validation_result.lesion_confidence:.2f}"
            )
        elif validation_result.mismatch_type == "abnormal_without_lesion":
            return (
                f"AI报告「{validation_result.ai_conclusion}」（置信度 {validation_result.ai_confidence:.2f}），"
                f"但影像未见病灶，需人工复核"
            )
        elif validation_result.mismatch_type == "confidence_mismatch":
            return (
                f"AI报告置信度较低（{validation_result.ai_confidence:.2f}），"
                f"影像发现{validation_result.lesion_type}，"
                f"建议重点复核"
            )
        return validation_result.difference_details or "未知差异"


# === 便捷函数 ===

def generate_workorder(
    validation_result: "ValidationResult",
    priority: "PriorityLevel",
) -> Workorder:
    """便捷函数：生成单个工单

    Args:
        validation_result: 交叉验证结果
        priority: 优先级评分结果

    Returns:
        Workorder 工单对象
    """
    generator = WorkorderGenerator()
    return generator.generate(validation_result, priority)


def save_workorders_to_json(workorders: list[Workorder], output_path: str) -> bool:
    """便捷函数：保存工单列表为JSON

    Args:
        workorders: Workorder 列表
        output_path: 输出文件路径

    Returns:
        是否保存成功
    """
    generator = WorkorderGenerator()
    return generator.save_to_json(workorders, output_path)


# === Task 12: 差异台账输出（JSONL格式）===

import csv
from typing import TypedDict


class LedgerEntry(TypedDict):
    """差异台账条目结构"""
    workorder_id: str
    study_uid: str
    patient_id: str
    ai_conclusion: str
    lesion_summary: str
    priority_tier: str
    severity: str
    mismatch_type: str
    logged_at: str
    validation_details: dict


class AuditLogger:
    """差异台账审计日志器：写入JSONL格式，供飞检举证和审计追溯"""

    def __init__(self):
        """初始化审计日志器"""
        self._entries: list[LedgerEntry] = []
        logger.info("审计日志器初始化")

    def log_difference(
        self,
        validation_result: "ValidationResult",
        workorder: Workorder,
    ) -> LedgerEntry:
        """记录差异到台账

        Args:
            validation_result: 交叉验证结果
            workorder: 工单对象

        Returns:
            台账条目
        """
        entry: LedgerEntry = {
            "workorder_id": workorder.workorder_id,
            "study_uid": validation_result.study_uid,
            "patient_id": validation_result.patient_id,
            "ai_conclusion": validation_result.ai_conclusion,
            "lesion_summary": workorder.lesion_summary,
            "priority_tier": workorder.priority_tier,
            "severity": validation_result.severity,
            "mismatch_type": validation_result.mismatch_type,
            "logged_at": datetime.now().isoformat(),
            "validation_details": {
                "ai_confidence": validation_result.ai_confidence,
                "lesion_type": validation_result.lesion_type,
                "body_location": validation_result.body_location,
                "lesion_confidence": validation_result.lesion_confidence,
                "lesion_coordinates": validation_result.lesion_coordinates,
                "difference_details": validation_result.difference_details,
            },
        }
        self._entries.append(entry)
        logger.debug(f"记录差异台账: {workorder.workorder_id}")
        return entry

    def append_to_ledger(
        self,
        entry: LedgerEntry,
        ledger_path: str,
    ) -> bool:
        """追加到台账文件（JSONL格式）

        Args:
            entry: 台账条目
            ledger_path: 台账文件路径

        Returns:
            是否追加成功
        """
        try:
            ledger_file = Path(ledger_path)
            ledger_file.parent.mkdir(parents=True, exist_ok=True)

            with open(ledger_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            logger.info(f"差异已追加至台账: {ledger_path}")
            return True
        except Exception as e:
            logger.error(f"追加台账失败: {e}")
            return False

    def generate_ledger_summary(
        self,
        ledger_path: str,
    ) -> dict:
        """生成差异台账汇总信息

        Args:
            ledger_path: 台账文件路径

        Returns:
            汇总信息字典
        """
        entries = self.read_ledger(ledger_path)

        if not entries:
            return {
                "total": 0,
                "by_tier": {"red": 0, "yellow": 0, "green": 0},
                "by_severity": {"high": 0, "medium": 0, "low": 0},
                "by_mismatch_type": {},
            }

        by_tier = {"red": 0, "yellow": 0, "green": 0}
        by_severity = {"high": 0, "medium": 0, "low": 0}
        by_mismatch_type: dict[str, int] = {}

        for entry in entries:
            tier = entry.get("priority_tier", "unknown")
            if tier in by_tier:
                by_tier[tier] += 1

            severity = entry.get("severity", "unknown")
            if severity in by_severity:
                by_severity[severity] += 1

            mismatch_type = entry.get("mismatch_type", "unknown")
            by_mismatch_type[mismatch_type] = by_mismatch_type.get(mismatch_type, 0) + 1

        return {
            "total": len(entries),
            "by_tier": by_tier,
            "by_severity": by_severity,
            "by_mismatch_type": by_mismatch_type,
        }

    def export_to_csv(
        self,
        workorders: list[Workorder],
        csv_path: str,
    ) -> bool:
        """导出工单列表为CSV格式（便于Excel查看）

        Args:
            workorders: Workorder 列表
            csv_path: 输出文件路径

        Returns:
            是否导出成功
        """
        try:
            output_file = Path(csv_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            fieldnames = [
                "workorder_id",
                "patient_id",
                "study_uid",
                "ai_conclusion",
                "ai_confidence",
                "lesion_summary",
                "lesion_type",
                "body_location",
                "priority_score",
                "priority_tier",
                "priority_label",
                "severity",
                "mismatch_type",
                "created_at",
                "status",
                "reviewer_notes",
            ]

            with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for wo in workorders:
                    writer.writerow(wo.to_dict())

            logger.info(f"工单已导出至CSV: {csv_path}")
            return True
        except Exception as e:
            logger.error(f"导出CSV失败: {e}")
            return False

    def get_ledger_stats(self, ledger_path: str) -> dict:
        """返回台账统计信息（总数、高优先级数等）

        Args:
            ledger_path: 台账文件路径

        Returns:
            统计信息字典
        """
        entries = self.read_ledger(ledger_path)

        total = len(entries)
        high_priority = sum(
            1 for e in entries if e.get("priority_tier") == "red"
        )
        high_severity = sum(
            1 for e in entries if e.get("severity") == "high"
        )

        return {
            "total": total,
            "high_priority_count": high_priority,
            "high_severity_count": high_severity,
            "file_path": ledger_path,
            "exists": Path(ledger_path).exists(),
        }

    def read_ledger(self, ledger_path: str) -> list[LedgerEntry]:
        """读取台账文件

        Args:
            ledger_path: 台账文件路径

        Returns:
            台账条目列表
        """
        ledger_file = Path(ledger_path)
        if not ledger_file.exists():
            logger.warning(f"台账文件不存在: {ledger_path}")
            return []

        entries = []
        try:
            with open(ledger_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            entry = json.loads(line)
                            entries.append(entry)
                        except json.JSONDecodeError:
                            logger.warning(f"跳过无效JSON行: {line[:50]}...")
        except Exception as e:
            logger.error(f"读取台账失败: {e}")

        return entries


def append_to_ledger(
    entry: LedgerEntry,
    ledger_path: str,
) -> bool:
    """便捷函数：追加条目到台账

    Args:
        entry: 台账条目
        ledger_path: 台账文件路径

    Returns:
        是否追加成功
    """
    logger_instance = AuditLogger()
    return logger_instance.append_to_ledger(entry, ledger_path)


def generate_ledger_summary(ledger_path: str) -> dict:
    """便捷函数：生成台账汇总

    Args:
        ledger_path: 台账文件路径

    Returns:
        汇总信息字典
    """
    logger_instance = AuditLogger()
    return logger_instance.generate_ledger_summary(ledger_path)


def get_ledger_stats(ledger_path: str) -> dict:
    """便捷函数：获取台账统计

    Args:
        ledger_path: 台账文件路径

    Returns:
        统计信息字典
    """
    logger_instance = AuditLogger()
    return logger_instance.get_ledger_stats(ledger_path)