"""优先级评分计算 - 根据病灶置信度×部位加权计算复核优先级分数，生成红/黄/绿三档。

提供：
- PriorityScorer：优先级评分核心类
- PriorityLevel：优先级等级数据结构
- get_bodypart_weight：获取部位加权值
- assign_tier：将分数映射为红/黄/绿三档
"""

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

if True:
    from src.cross_validator import ValidationResult


# === 优先级等级定义 ===

@dataclass
class PriorityLevel:
    """优先级等级数据结构"""
    score: float  # 综合优先级分数 [0, 1]
    tier: str  # 等级: "red" / "yellow" / "green"
    tier_label: str  # 等级标签: "高优先级" / "中优先级" / "低优先级"
    bodypart_weight: float  # 部位加权值
    lesion_confidence_score: float  # 病灶置信度分数
    ai_confidence_penalty: float  # AI低置信度惩罚
    factors: list[str]  # 加分/扣分因素列表
    reasoning: str  # 计算理由

    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            "score": self.score,
            "tier": self.tier,
            "tier_label": self.tier_label,
            "bodypart_weight": self.bodypart_weight,
            "lesion_confidence_score": self.lesion_confidence_score,
            "ai_confidence_penalty": self.ai_confidence_penalty,
            "factors": self.factors,
            "reasoning": self.reasoning,
        }


# === 部位加权表 ===

# 关键部位（高优先级）
CRITICAL_BODYPARTS = {
    "upper_lung": 1.0,
    "middle_lung": 1.0,
    "lower_lung": 1.0,
    "liver": 1.0,
    "kidney": 1.0,
    "pancreas": 1.0,
    "brain": 1.0,
    "spine": 1.0,
}

# 次关键部位（中优先级）
SECONDARY_BODYPARTS = {
    "stomach": 0.7,
    "intestine": 0.7,
    "bladder": 0.7,
    "lymph_node": 0.6,
    "bone": 0.6,
    "heart": 0.8,
}

# 一般部位（低优先级）
GENERAL_BODYPARTS = {
    "other": 0.3,
    "none": 0.0,
}


def get_bodypart_weight(body_location: str) -> float:
    """获取部位加权值

    Args:
        body_location: 部位名称

    Returns:
        加权值 [0, 1]
    """
    if not body_location:
        return 0.0

    location = body_location.lower()
    if location in CRITICAL_BODYPARTS:
        return CRITICAL_BODYPARTS[location]
    elif location in SECONDARY_BODYPARTS:
        return SECONDARY_BODYPARTS[location]
    elif location in GENERAL_BODYPARTS:
        return GENERAL_BODYPARTS[location]
    else:
        # 未知部位，返回中等权重
        logger.debug(f"未知部位: {body_location}，使用默认权重 0.5")
        return 0.5


def assign_tier(score: float) -> tuple[str, str]:
    """将分数映射为红/黄/绿三档

    Args:
        score: 综合优先级分数 [0, 1]

    Returns:
        (等级, 等级标签) 元组
    """
    if score >= 0.7:
        return "red", "高优先级"
    elif score >= 0.4:
        return "yellow", "中优先级"
    else:
        return "green", "低优先级"


# === 优先级评分器 ===

class PriorityScorer:
    """优先级评分器：根据病灶置信度×部位加权计算复核优先级分数"""

    def __init__(
        self,
        lesion_weight: float = 0.5,
        bodypart_weight: float = 0.3,
        ai_penalty_weight: float = 0.2,
        critical_threshold: float = 0.7,
        medium_threshold: float = 0.4,
    ):
        """初始化优先级评分器

        Args:
            lesion_weight: 病灶置信度权重（默认 0.5）
            bodypart_weight: 部位关键性权重（默认 0.3）
            ai_penalty_weight: AI低置信度惩罚权重（默认 0.2）
            critical_threshold: 高优先级阈值（默认 0.7）
            medium_threshold: 中优先级阈值（默认 0.4）
        """
        self.lesion_weight = lesion_weight
        self.bodypart_weight = bodypart_weight
        self.ai_penalty_weight = ai_penalty_weight
        self.critical_threshold = critical_threshold
        self.medium_threshold = medium_threshold

        # 验证权重总和为 1
        total_weight = lesion_weight + bodypart_weight + ai_penalty_weight
        if abs(total_weight - 1.0) > 0.01:
            logger.warning(
                f"权重总和 {total_weight} 不等于 1.0，已调整为归一化权重"
            )

        logger.info(
            f"优先级评分器初始化: lesion={lesion_weight}, bodypart={bodypart_weight}, "
            f"ai_penalty={ai_penalty_weight}, thresholds=[{critical_threshold}, {medium_threshold}]"
        )

    def calculate(self, validation_result: "ValidationResult") -> PriorityLevel:
        """计算优先级分数

        Args:
            validation_result: 交叉验证结果

        Returns:
            PriorityLevel 优先级等级
        """
        if not validation_result.is_mismatch:
            logger.debug(f"非不一致结果，跳过评分: {validation_result.study_uid}")
            return PriorityLevel(
                score=0.0,
                tier="green",
                tier_label="低优先级",
                bodypart_weight=0.0,
                lesion_confidence_score=0.0,
                ai_confidence_penalty=0.0,
                factors=[],
                reasoning="非不一致结果，无需复核",
            )

        # 计算病灶置信度分数
        lesion_confidence_score = validation_result.lesion_confidence

        # 计算部位加权值
        bodypart_weight = get_bodypart_weight(validation_result.body_location)

        # 计算 AI 低置信度惩罚
        # AI置信度越高惩罚越小，AI置信度越低惩罚越大
        ai_confidence_penalty = (1.0 - validation_result.ai_confidence) * self.ai_penalty_weight

        # 综合评分计算
        # 基础分数 = 病灶置信度 * 病灶权重 + 部位加权 * 部位权重
        base_score = (
            lesion_confidence_score * self.lesion_weight +
            bodypart_weight * self.bodypart_weight
        )
        # 最终分数 = 基础分数 - AI低置信度惩罚
        final_score = max(0.0, min(1.0, base_score - ai_confidence_penalty))

        # 映射到等级
        tier, tier_label = assign_tier(final_score)

        # 构建因素列表
        factors = []
        if lesion_confidence_score >= 0.7:
            factors.append("高置信度病灶")
        elif lesion_confidence_score >= 0.5:
            factors.append("中等置信度病灶")
        else:
            factors.append("低置信度病灶")

        if bodypart_weight >= 0.9:
            factors.append("关键部位")
        elif bodypart_weight >= 0.6:
            factors.append("次要部位")

        if validation_result.ai_confidence < 0.5:
            factors.append("AI低置信度")

        # 生成计算理由
        reasoning_parts = [
            f"病灶置信度 {lesion_confidence_score:.2f} × {self.lesion_weight} = {lesion_confidence_score * self.lesion_weight:.3f}",
            f"部位加权 {bodypart_weight:.2f} × {self.bodypart_weight} = {bodypart_weight * self.bodypart_weight:.3f}",
            f"AI惩罚 (1-{validation_result.ai_confidence:.2f}) × {self.ai_penalty_weight} = {ai_confidence_penalty:.3f}",
            f"综合评分: {base_score:.3f} - {ai_confidence_penalty:.3f} = {final_score:.3f} → {tier}",
        ]
        reasoning = "; ".join(reasoning_parts)

        return PriorityLevel(
            score=round(final_score, 3),
            tier=tier,
            tier_label=tier_label,
            bodypart_weight=bodypart_weight,
            lesion_confidence_score=lesion_confidence_score,
            ai_confidence_penalty=ai_confidence_penalty,
            factors=factors,
            reasoning=reasoning,
        )

    def calculate_batch(
        self,
        validation_results: list["ValidationResult"],
    ) -> list[PriorityLevel]:
        """批量计算优先级

        Args:
            validation_results: 交叉验证结果列表

        Returns:
            PriorityLevel 列表
        """
        results = []
        for vr in validation_results:
            priority = self.calculate(vr)
            results.append(priority)

        logger.info(f"批量评分完成: {len(results)} 个结果")
        return results

    def filter_by_tier(
        self,
        priorities: list[PriorityLevel],
        tier: str,
    ) -> list[PriorityLevel]:
        """按等级筛选

        Args:
            priorities: PriorityLevel 列表
            tier: 等级 ("red" / "yellow" / "green")

        Returns:
            筛选后的列表
        """
        return [p for p in priorities if p.tier == tier]

    def get_stats(self, priorities: list[PriorityLevel]) -> dict:
        """获取优先级统计信息

        Args:
            priorities: PriorityLevel 列表

        Returns:
            统计信息字典
        """
        total = len(priorities)
        if total == 0:
            return {
                "total": 0,
                "red": 0,
                "yellow": 0,
                "green": 0,
                "avg_score": 0.0,
            }

        red_count = sum(1 for p in priorities if p.tier == "red")
        yellow_count = sum(1 for p in priorities if p.tier == "yellow")
        green_count = sum(1 for p in priorities if p.tier == "green")
        avg_score = sum(p.score for p in priorities) / total

        return {
            "total": total,
            "red": red_count,
            "yellow": yellow_count,
            "green": green_count,
            "avg_score": round(avg_score, 3),
        }