"""交叉验证引擎 - 比较AI报告与病灶检测结果，识别不一致情况。

提供：
- CrossValidator：交叉验证核心类
- ValidationResult：差异结果数据结构
- detect_normal_mismatch：检测「AI正常但发现病灶」的不一致
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.ai_report_parser import AiReport
    from src.lesion_detector_sim import LesionResult


# 定义常见的「未见明显异常」表述
NORMAL_CONCLUSIONS = {
    "未见明显异常",
    "未见异常",
    "未见明确异常",
    "未见明显病变",
    "未见明确病变",
    "未见实质性病变",
    "影像未见明显异常",
    "检查未见明显异常",
    "未发现明显异常",
    "未发现异常",
    "正常",
    "未见特殊异常",
    "未见异常密度影",
    "未见异常信号影",
}

# 低置信度阈值（低于此值视为AI低置信度）
LOW_CONFIDENCE_THRESHOLD = 0.5

# 关键部位定义（需要高优先级复核）
CRITICAL_BODY_LOCATIONS = {
    "upper_lung", "middle_lung", "lower_lung",  # 肺部
    "liver", "kidney", "pancreas",  # 腹部重要脏器
    "brain", "spine",  # 中枢神经
}

# 次关键部位
SECONDARY_BODY_LOCATIONS = {
    "stomach", "intestine", "bladder",  # 消化系统
    "lymph_node", "bone",  # 其他
}


@dataclass
class BodyPartCriticality:
    """部位关键性标注"""
    body_location: str
    is_critical: bool
    criticality_level: str  # "critical" / "secondary" / "general"
    annotation: str  # 关键性说明


@dataclass
class SeverityClassification:
    """差异严重程度分类结果"""
    severity: str  # "high" / "medium" / "low"
    confidence_level: str  # "high" / "medium" / "low" (AI confidence)
    lesion_confidence: float
    body_part_score: float
    overall_score: float
    reasoning: str  # 分类理由


@dataclass
class ValidationResult:
    """交叉验证差异结果数据结构"""
    study_uid: str
    patient_id: str
    ai_conclusion: str
    ai_confidence: float
    lesion_detected: bool
    lesion_type: str
    lesion_confidence: float
    body_location: str
    lesion_coordinates: list
    is_mismatch: bool  # 是否存在不一致
    mismatch_type: str  # 不一致类型: "normal_with_lesion" / "abnormal_without_lesion" / "confidence_mismatch" / "none"
    severity: str  # 严重程度: "high" / "medium" / "low"
    difference_details: str = ""  # 差异细节描述
    slice_index: int = 0

    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            "study_uid": self.study_uid,
            "patient_id": self.patient_id,
            "ai_conclusion": self.ai_conclusion,
            "ai_confidence": self.ai_confidence,
            "lesion_detected": self.lesion_detected,
            "lesion_type": self.lesion_type,
            "lesion_confidence": self.lesion_confidence,
            "body_location": self.body_location,
            "lesion_coordinates": self.lesion_coordinates,
            "is_mismatch": self.is_mismatch,
            "mismatch_type": self.mismatch_type,
            "severity": self.severity,
            "difference_details": self.difference_details,
            "slice_index": self.slice_index,
        }


class CrossValidator:
    """交叉验证器：比较AI报告与病灶检测结果"""

    def __init__(self, normal_conclusions: Optional[set[str]] = None):
        """初始化交叉验证器

        Args:
            normal_conclusions: 视为「正常」的结论集合，None时使用默认集合
        """
        self.normal_conclusions = normal_conclusions or NORMAL_CONCLUSIONS.copy()
        self._last_validation: Optional[ValidationResult] = None
        logger.info(f"交叉验证器初始化，正常结论定义数: {len(self.normal_conclusions)}")

    def validate_pair(
        self,
        ai_report: "AiReport",
        lesion_result: "LesionResult",
    ) -> ValidationResult:
        """验证单个AI报告与病灶检测结果的配对

        Args:
            ai_report: AI报告对象
            lesion_result: 病灶检测结果对象

        Returns:
            ValidationResult 差异结果
        """
        # 判断AI结论是否为「正常」
        is_ai_normal = self._is_normal_conclusion(ai_report.ai_conclusion)

        # 判断是否检测到病灶
        lesion_detected = lesion_result.is_detected

        # AI正常但发现病灶（核心检测场景）
        if is_ai_normal and lesion_detected:
            mismatch_type = "normal_with_lesion"
            severity = self._calculate_severity(lesion_result)
        # AI异常但未检测到病灶
        elif not is_ai_normal and not lesion_detected:
            mismatch_type = "abnormal_without_lesion"
            severity = "low"
        # AI低置信度但影像有病灶
        elif ai_report.ai_confidence < LOW_CONFIDENCE_THRESHOLD and lesion_detected:
            mismatch_type = "confidence_mismatch"
            severity = self._calculate_severity(lesion_result)
        else:
            mismatch_type = "none"
            severity = "none"

        is_mismatch = mismatch_type != "none"

        # 提取差异细节
        details = self.extract_difference_details(
            ai_report, lesion_result, mismatch_type
        ) if is_mismatch else ""

        result = ValidationResult(
            study_uid=ai_report.study_uid,
            patient_id=ai_report.patient_id,
            ai_conclusion=ai_report.ai_conclusion,
            ai_confidence=ai_report.ai_confidence,
            lesion_detected=lesion_detected,
            lesion_type=lesion_result.lesion_type if lesion_detected else "none",
            lesion_confidence=lesion_result.lesion_confidence if lesion_detected else 0.0,
            body_location=lesion_result.body_location if lesion_detected else "none",
            lesion_coordinates=lesion_result.lesion_coordinates if lesion_detected else [],
            is_mismatch=is_mismatch,
            mismatch_type=mismatch_type,
            severity=severity,
            difference_details=details,
            slice_index=lesion_result.slice_index if lesion_detected else 0,
        )

        self._last_validation = result
        return result

    def _is_normal_conclusion(self, conclusion: str) -> bool:
        """判断结论是否为「正常」表述

        Args:
            conclusion: 结论文本

        Returns:
            True 表示正常
        """
        if not conclusion:
            return False
        # 精确匹配或包含匹配
        if conclusion in self.normal_conclusions:
            return True
        # 模糊匹配：包含「未见」且不包含「异常」以外的危险词
        if "未见" in conclusion and "异常" in conclusion:
            return True
        return False

    def _calculate_severity(self, lesion_result: "LesionResult") -> str:
        """计算严重程度

        Args:
            lesion_result: 病灶检测结果

        Returns:
            严重程度: high / medium / low
        """
        # 高置信度 + 关键部位 = 高严重程度
        high_confidence = lesion_result.lesion_confidence >= 0.7
        critical_locations = {"upper_lung", "middle_lung", "lower_lung", "liver", "kidney"}
        is_critical = lesion_result.body_location in critical_locations

        # 高置信度病灶在任何部位都值得关注
        if lesion_result.lesion_confidence >= 0.8:
            return "high"
        elif high_confidence and is_critical:
            return "high"
        elif lesion_result.lesion_confidence >= 0.5:
            return "medium"
        else:
            return "low"

    def detect_normal_mismatch(
        self,
        ai_reports: list["AiReport"],
        lesion_results: list["LesionResult"],
    ) -> list[ValidationResult]:
        """检测「AI正常但发现病灶」的不一致案例

        Args:
            ai_reports: AI报告列表
            lesion_results: 病灶检测结果列表

        Returns:
            存在不一致的 ValidationResult 列表
        """
        results = []

        for report in ai_reports:
            is_ai_normal = self._is_normal_conclusion(report.ai_conclusion)
            if not is_ai_normal:
                continue

            # 查找对应的病灶结果
            matching_lesions = [
                lr for lr in lesion_results
                if lr.study_uid == report.study_uid
            ]

            for lesion_result in matching_lesions:
                if lesion_result.is_detected:
                    validation = self.validate_pair(report, lesion_result)
                    if validation.is_mismatch:
                        results.append(validation)

        logger.info(f"检测到 {len(results)} 例「AI正常但发现病灶」不一致")
        return results

    def extract_difference_details(
        self,
        ai_report: "AiReport",
        lesion_result: "LesionResult",
        mismatch_type: str,
    ) -> str:
        """提取差异细节描述文本

        Args:
            ai_report: AI报告对象
            lesion_result: 病灶检测结果对象
            mismatch_type: 不一致类型

        Returns:
            差异描述文本
        """
        if mismatch_type == "normal_with_lesion":
            return (
                f"AI报告结论「{ai_report.ai_conclusion}」（置信度{ai_report.ai_confidence:.2f}），"
                f"但影像发现{lesion_result.lesion_type}病灶，"
                f"位于{lesion_result.body_location}，"
                f"置信度{lesion_result.lesion_confidence:.2f}，"
                f"坐标{lesion_result.lesion_coordinates}。"
            )
        elif mismatch_type == "abnormal_without_lesion":
            return (
                f"AI报告结论「{ai_report.ai_conclusion}」（置信度{ai_report.ai_confidence:.2f}），"
                f"但影像未见病灶，需人工复核。"
            )
        elif mismatch_type == "confidence_mismatch":
            return (
                f"AI报告置信度较低（{ai_report.ai_confidence:.2f}），"
                f"但影像发现{lesion_result.lesion_type}病灶，"
                f"建议重点复核。"
            )
        return ""

    def filter_by_threshold(
        self,
        results: list[ValidationResult],
        min_confidence: float,
    ) -> list[ValidationResult]:
        """按病灶置信度阈值过滤差异结果

        Args:
            results: ValidationResult 列表
            min_confidence: 最小置信度阈值

        Returns:
            过滤后的结果列表
        """
        return [
            r for r in results
            if r.lesion_confidence >= min_confidence
        ]

    def filter_by_severity(
        self,
        results: list[ValidationResult],
        severity: str,
    ) -> list[ValidationResult]:
        """按严重程度过滤差异结果

        Args:
            results: ValidationResult 列表
            severity: 严重程度 (high/medium/low)

        Returns:
            过滤后的结果列表
        """
        return [r for r in results if r.severity == severity]

    def get_mismatch_stats(
        self,
        results: list[ValidationResult],
    ) -> dict:
        """获取差异统计信息

        Args:
            results: ValidationResult 列表

        Returns:
            统计信息字典
        """
        total = len(results)
        normal_with_lesion = sum(1 for r in results if r.mismatch_type == "normal_with_lesion")
        abnormal_without_lesion = sum(1 for r in results if r.mismatch_type == "abnormal_without_lesion")
        confidence_mismatch = sum(1 for r in results if r.mismatch_type == "confidence_mismatch")

        high_severity = sum(1 for r in results if r.severity == "high")
        medium_severity = sum(1 for r in results if r.severity == "medium")
        low_severity = sum(1 for r in results if r.severity == "low")

        return {
            "total_mismatches": total,
            "normal_with_lesion": normal_with_lesion,
            "abnormal_without_lesion": abnormal_without_lesion,
            "confidence_mismatch": confidence_mismatch,
            "high_severity": high_severity,
            "medium_severity": medium_severity,
            "low_severity": low_severity,
        }

    def classify_difference_severity(
        self,
        validation_result: ValidationResult,
    ) -> SeverityClassification:
        """对差异结果进行严重程度分类

        综合病灶置信度、部位关键性、AI置信度等多个维度计算综合严重程度。

        Args:
            validation_result: 差异验证结果

        Returns:
            SeverityClassification 严重程度分类结果
        """
        # 计算部位加权分（关键脏器得分更高）
        body_part_score = self._calculate_body_part_score(validation_result.body_location)

        # 计算综合分数：病灶置信度 * 部位加权 + AI置信度因子
        lesion_conf = validation_result.lesion_confidence
        ai_conf = validation_result.ai_confidence

        # 综合分数 = 病灶置信度权重 * 病灶分数 + 部位权重 * 部位分数 + (1 - AI置信度)作为惩罚
        overall_score = (
            lesion_conf * 0.5 +  # 病灶置信度权重
            body_part_score * 0.3 +  # 部位关键性权重
            (1 - ai_conf) * 0.2  # AI低置信度惩罚
        )

        # 根据综合分数确定严重程度
        if overall_score >= 0.7:
            severity = "high"
        elif overall_score >= 0.4:
            severity = "medium"
        else:
            severity = "low"

        # 判断病灶置信度级别
        if lesion_conf >= 0.7:
            conf_level = "high"
        elif lesion_conf >= 0.4:
            conf_level = "medium"
        else:
            conf_level = "low"

        reasoning = (
            f"病灶置信度 {lesion_conf:.2f}（{conf_level}），"
            f"部位关键性 {body_part_score:.2f}，"
            f"AI置信度 {ai_conf:.2f}，"
            f"综合评分 {overall_score:.2f} → {severity}"
        )

        return SeverityClassification(
            severity=severity,
            confidence_level=conf_level,
            lesion_confidence=lesion_conf,
            body_part_score=body_part_score,
            overall_score=overall_score,
            reasoning=reasoning,
        )

    def _calculate_body_part_score(self, body_location: str) -> float:
        """计算部位关键性得分

        Args:
            body_location: 部位名称

        Returns:
            关键性得分 0.0-1.0
        """
        if not body_location or body_location == "none":
            return 0.0

        if body_location in CRITICAL_BODY_LOCATIONS:
            return 1.0
        elif body_location in SECONDARY_BODY_LOCATIONS:
            return 0.6
        else:
            return 0.3

    def annotate_bodypart_criticality(
        self,
        validation_result: ValidationResult,
    ) -> BodyPartCriticality:
        """标注部位关键性

        Args:
            validation_result: 差异验证结果

        Returns:
            BodyPartCriticality 部位关键性标注
        """
        location = validation_result.body_location

        if location in CRITICAL_BODY_LOCATIONS:
            is_critical = True
            level = "critical"
            annotation = f"关键部位：{location}，需优先复核"
        elif location in SECONDARY_BODY_LOCATIONS:
            is_critical = False
            level = "secondary"
            annotation = f"次要部位：{location}，建议关注"
        else:
            is_critical = False
            level = "general"
            annotation = f"一般部位：{location}，常规处理"

        return BodyPartCriticality(
            body_location=location,
            is_critical=is_critical,
            criticality_level=level,
            annotation=annotation,
        )

    def generate_difference_narrative(
        self,
        validation_result: ValidationResult,
    ) -> str:
        """生成差异描述文本（供人工复核参考）

        生成结构化的差异描述，包含关键信息和复核建议。

        Args:
            validation_result: 差异验证结果

        Returns:
            差异描述文本
        """
        # 获取部位关键性标注
        criticality = self.annotate_bodypart_criticality(validation_result)

        # 获取严重程度分类
        severity_class = self.classify_difference_severity(validation_result)

        # 构建叙事文本
        lines = [
            f"【差异预警】患者 {validation_result.patient_id}，检查 {validation_result.study_uid}",
            f"AI报告结论：「{validation_result.ai_conclusion}」（置信度 {validation_result.ai_confidence:.2f}）",
            f"影像发现：{validation_result.lesion_type}，"
            f"位于 {validation_result.body_location}，"
            f"置信度 {validation_result.lesion_confidence:.2f}",
        ]

        if validation_result.lesion_coordinates:
            lines.append(f"病灶坐标：{validation_result.lesion_coordinates}")

        lines.append(f"部位关键性：{criticality.annotation}")
        lines.append(f"严重程度：{severity_class.severity}（{severity_class.reasoning}）")

        # 添加复核建议
        if severity_class.severity == "high":
            lines.append("建议：立即人工复核，优先处理")
        elif severity_class.severity == "medium":
            lines.append("建议：尽快安排人工复核")
        else:
            lines.append("建议：常规记录，定期跟踪")

        return "\n".join(lines)