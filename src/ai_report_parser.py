"""AI 报告 JSON 解析器 - 解析 AI 报告 JSON 文件，提取结论文本与置信度。

提供：
- AiReportLoader：加载单份 AI 报告 JSON
- AiReportBatchLoader：批量加载目录下所有 AI 报告 JSON
- parse_conclusion：提取 AI 结论文本与置信度
- validate_report_schema：验证字段完整性
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.dicom_reader import DicomMetadata, DicomSliceIterator


@dataclass
class AiReport:
    """AI 报告数据结构"""
    patient_id: str
    study_uid: str
    ai_conclusion: str
    ai_confidence: float
    report_timestamp: Optional[str] = None
    model_name: Optional[str] = None
    lesion_coordinates: Optional[list] = None
    lesion_type: Optional[str] = None
    raw_data: Optional[dict] = None

    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            "patient_id": self.patient_id,
            "study_uid": self.study_uid,
            "ai_conclusion": self.ai_conclusion,
            "ai_confidence": self.ai_confidence,
            "report_timestamp": self.report_timestamp,
            "model_name": self.model_name,
            "lesion_coordinates": self.lesion_coordinates,
            "lesion_type": self.lesion_type,
        }


class AiReportLoader:
    """加载单份 AI 报告 JSON 文件"""

    def load_from_json(self, json_path: str) -> Optional[AiReport]:
        """从 JSON 文件加载 AI 报告

        Args:
            json_path: JSON 文件路径

        Returns:
            AiReport 对象，加载失败时返回 None
        """
        path = Path(json_path)
        if not path.exists():
            logger.error(f"AI 报告文件不存在: {json_path}")
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析失败 {json_path}: {e}")
            return None
        except Exception as e:
            logger.error(f"读取文件失败 {json_path}: {e}")
            return None

        if not validate_report_schema(data):
            logger.warning(f"AI 报告字段不完整: {json_path}")
            return None

        return parse_ai_report_from_data(data)

    def load_from_dict(self, data: dict) -> Optional[AiReport]:
        """从字典加载 AI 报告

        Args:
            data: AI 报告字典数据

        Returns:
            AiReport 对象，数据无效时返回 None
        """
        if not validate_report_schema(data):
            return None
        return parse_ai_report_from_data(data)


class AiReportBatchLoader:
    """批量加载目录下所有 AI 报告 JSON"""

    def __init__(self):
        self.loader = AiReportLoader()

    def load_folder(self, folder_path: str) -> list[AiReport]:
        """批量加载目录下所有 JSON 文件

        Args:
            folder_path: 文件夹路径

        Returns:
            AiReport 对象列表
        """
        folder = Path(folder_path)
        if not folder.is_dir():
            logger.error(f"文件夹不存在或不是目录: {folder_path}")
            return []

        results = []
        # 使用 set 避免 Windows 文件系统大小写不敏感导致的重复
        seen_files = set()
        # Windows 文件系统大小写不敏感，glob 已经会匹配所有变体
        json_files = list(folder.glob("*.json"))

        for json_file in json_files:
            # Windows 文件系统大小写不敏感，避免重复处理同一文件
            file_key = str(json_file.resolve()).lower()
            if file_key in seen_files:
                continue
            seen_files.add(file_key)
            report = self.loader.load_from_json(str(json_file))
            if report is not None:
                results.append(report)

        logger.info(f"批量加载完成: {len(results)}/{len(json_files)} 成功")
        return results

    def load_files(self, file_paths: list[str]) -> list[AiReport]:
        """批量加载指定文件列表

        Args:
            file_paths: JSON 文件路径列表

        Returns:
            AiReport 对象列表
        """
        results = []
        for path in file_paths:
            report = self.loader.load_from_json(path)
            if report is not None:
                results.append(report)

        logger.info(f"批量加载完成: {len(results)}/{len(file_paths)} 成功")
        return results


def parse_ai_report_from_data(data: dict) -> AiReport:
    """从字典数据解析为 AiReport 对象

    Args:
        data: AI 报告字典数据

    Returns:
        AiReport 对象
    """
    return AiReport(
        patient_id=str(data.get("patient_id", "")),
        study_uid=str(data.get("study_uid", "")),
        ai_conclusion=str(data.get("ai_conclusion", "")),
        ai_confidence=float(data.get("ai_confidence", 0.0)),
        report_timestamp=data.get("report_timestamp"),
        model_name=data.get("model_name"),
        lesion_coordinates=data.get("lesion_coordinates"),
        lesion_type=data.get("lesion_type"),
        raw_data=data,
    )


def parse_conclusion(report: AiReport) -> tuple[str, float]:
    """提取 AI 结论文本与置信度

    Args:
        report: AiReport 对象

    Returns:
        (结论文本, 置信度) 元组
    """
    return report.ai_conclusion, report.ai_confidence


def validate_report_schema(report: dict) -> bool:
    """验证 AI 报告 JSON 字段完整性

    Args:
        report: AI 报告字典数据

    Returns:
        True 表示字段完整，False 表示缺失必要字段
    """
    required_fields = ["patient_id", "study_uid", "ai_conclusion", "ai_confidence"]

    for field_name in required_fields:
        if field_name not in report:
            logger.warning(f"AI 报告缺少必要字段: {field_name}")
            return False

    # 验证 ai_confidence 是有效数值
    try:
        confidence = float(report["ai_confidence"])
        if not (0.0 <= confidence <= 1.0):
            logger.warning(f"ai_confidence 超出有效范围 [0, 1]: {confidence}")
            return False
    except (ValueError, TypeError):
        logger.warning(f"ai_confidence 不是有效数值: {report['ai_confidence']}")
        return False

    return True


def get_reports_by_conclusion(reports: list[AiReport], conclusion: str) -> list[AiReport]:
    """筛选指定结论的 AI 报告

    Args:
        reports: AiReport 列表
        conclusion: 结论文本

    Returns:
        匹配的 AiReport 列表
    """
    return [r for r in reports if r.ai_conclusion == conclusion]


def get_high_confidence_reports(reports: list[AiReport], threshold: float = 0.8) -> list[AiReport]:
    """筛选高置信度报告

    Args:
        reports: AiReport 列表
        threshold: 置信度阈值（默认 0.8）

    Returns:
        高于阈值的 AiReport 列表
    """
    return [r for r in reports if r.ai_confidence >= threshold]


# === Task 5: AI报告与影像关联匹配 ===


@dataclass
class PairedInfo:
    """配对信息：AI报告与DICOM影像的关联结果"""
    report: AiReport
    dicom_metadata: "Optional[DicomMetadata]" = None
    series_uid: Optional[str] = None
    slice_count: int = 0
    is_paired: bool = False


@dataclass
class MappingStats:
    """映射统计信息"""
    total_reports: int = 0
    paired_count: int = 0
    unpaired_count: int = 0
    paired_reports: list = field(default_factory=list)
    unpaired_reports: list = field(default_factory=list)


class ReportMapper:
    """AI报告与DICOM影像的关联匹配器"""

    def __init__(self):
        self._paired: dict[str, PairedInfo] = {}  # study_uid -> PairedInfo
        self._stats: Optional[MappingStats] = None

    def map_reports_to_series(
        self,
        ai_reports: list[AiReport],
        dicom_series_list: dict[str, "DicomSliceIterator"]
    ) -> dict[str, PairedInfo]:
        """将AI报告与DICOM系列进行关联匹配

        Args:
            ai_reports: AI报告列表
            dicom_series_list: DICOM系列字典 {series_uid: DicomSliceIterator}

        Returns:
            以 study_uid 为键的配对信息字典
        """
        self._paired.clear()

        # 构建 series_uid -> series_info 的反向索引
        series_info_map: dict[str, dict] = {}
        for series_uid, iterator in dicom_series_list.items():
            series_info_map[series_uid] = {
                "iterator": iterator,
                "slice_count": len(iterator),
            }

        for report in ai_reports:
            study_uid = report.study_uid
            paired_info = PairedInfo(report=report, is_paired=False)

            # 在 dicom_series_list 中查找匹配的 series
            for series_uid, series_info in series_info_map.items():
                iterator = series_info["iterator"]
                # 检查该系列的元数据中是否有匹配的 patient_id
                if self._match_report_to_series(report, iterator):
                    paired_info.dicom_metadata = None  # 简化处理，不存储完整metadata
                    paired_info.series_uid = series_uid
                    paired_info.slice_count = series_info["slice_count"]
                    paired_info.is_paired = True
                    break

            self._paired[study_uid] = paired_info

        self._stats = None  # 重置统计缓存
        self._log_mapping_result()
        return self._paired

    def _match_report_to_series(self, report: AiReport, iterator: "DicomSliceIterator") -> bool:
        """检查AI报告是否与某个DICOM系列匹配

        通过 patient_id 匹配（简化实现）
        """
        # 遍历切片的元数据，检查 patient_id 是否匹配
        for meta in iterator.series_metadata:
            if meta.patient_id == report.patient_id:
                return True
        return False

    def find_unpaired_reports(self) -> list[AiReport]:
        """找出无法匹配的AI报告

        Returns:
            无法匹配到DICOM影像的AI报告列表
        """
        unpaired = []
        for paired_info in self._paired.values():
            if not paired_info.is_paired:
                unpaired.append(paired_info.report)
        logger.info(f"无法匹配的AI报告数: {len(unpaired)}")
        return unpaired

    def get_paired_info(self, study_uid: str) -> Optional[PairedInfo]:
        """获取指定study_uid的配对信息

        Args:
            study_uid: 研究UID

        Returns:
            配对信息，不存在时返回None
        """
        return self._paired.get(study_uid)

    def get_all_paired(self) -> list[PairedInfo]:
        """获取所有配对成功的信息"""
        return [p for p in self._paired.values() if p.is_paired]

    def get_stats(self) -> MappingStats:
        """获取映射统计信息

        Returns:
            MappingStats 对象
        """
        if self._stats is None:
            paired_list = []
            unpaired_list = []
            for p in self._paired.values():
                if p.is_paired:
                    paired_list.append(p)
                else:
                    unpaired_list.append(p.report)

            self._stats = MappingStats(
                total_reports=len(self._paired),
                paired_count=len(paired_list),
                unpaired_count=len(unpaired_list),
                paired_reports=paired_list,
                unpaired_reports=unpaired_list,
            )
        return self._stats

    def _log_mapping_result(self):
        """记录映射结果统计"""
        stats = self.get_stats()
        logger.info(
            f"AI报告与影像映射完成: "
            f"总数={stats.total_reports}, "
            f"配对成功={stats.paired_count}, "
            f"未匹配={stats.unpaired_count}"
        )