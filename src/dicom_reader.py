"""DICOM 读取模块 - 读取本地脱敏 DICOM 文件夹，提取影像元数据。

提供：
- DicomScanner：扫描文件夹中的 DICOM 文件
- DicomMetadataReader：读取 DICOM 元数据
- validate_dicom：验证 DICOM 格式有效性
"""

import os
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class DicomMetadata:
    """DICOM 元数据结构"""
    study_uid: str
    series_uid: str
    modality: str
    patient_id: str
    file_path: str


class DicomScanner:
    """扫描指定文件夹，返回所有 DICOM 文件路径"""

    DICOM_EXTENSIONS = {".dcm", ".dicom", ".DCM", ".DICOM"}
    _magic_bytes = [b"DICM", b"ACDSE", b"\x08\x00\x00\x00\x10\x00"]

    def scan_folder(self, folder_path: str) -> list[str]:
        """扫描文件夹，返回所有 DICOM 文件的绝对路径列表

        Args:
            folder_path: 文件夹路径

        Returns:
            DICOM 文件路径列表（按路径字母序排序）
        """
        folder = Path(folder_path)
        if not folder.is_dir():
            logger.warning(f"文件夹不存在或不是目录: {folder_path}")
            return []

        dcm_files = []
        for root, _, files in os.walk(folder):
            for fname in files:
                fpath = Path(root) / fname
                if self._is_dicom_file(fpath):
                    dcm_files.append(str(fpath.resolve()))

        dcm_files.sort()
        logger.info(f"在 {folder_path} 中扫描到 {len(dcm_files)} 个 DICOM 文件")
        return dcm_files

    def _is_dicom_file(self, path: Path) -> bool:
        """判断文件是否为 DICOM 文件（基于扩展名或文件头）"""
        if path.suffix in self.DICOM_EXTENSIONS:
            return True
        try:
            with open(path, "rb") as f:
                header = f.read(132)
                if len(header) >= 132 and header[128:132] == b"DICM":
                    return True
        except (OSError, IOError):
            pass
        return False


class DicomMetadataReader:
    """读取 DICOM 文件元数据"""

    def read_metadata(self, dicom_path: str) -> Optional[DicomMetadata]:
        """读取单个 DICOM 文件的元数据

        Args:
            dicom_path: DICOM 文件路径

        Returns:
            DicomMetadata 对象，读取失败时返回 None
        """
        try:
            import pydicom
        except ImportError:
            logger.error("pydicom 未安装，请运行: pip install pydicom")
            return None

        try:
            ds = pydicom.dcmread(dicom_path)

            study_uid = str(getattr(ds, "StudyInstanceUID", ""))
            series_uid = str(getattr(ds, "SeriesInstanceUID", ""))
            modality = str(getattr(ds, "Modality", ""))
            patient_id = str(getattr(ds, "PatientID", ""))

            if not study_uid:
                logger.warning(f"DICOM 文件缺少 StudyInstanceUID: {dicom_path}")
                return None

            metadata = DicomMetadata(
                study_uid=study_uid,
                series_uid=series_uid,
                modality=modality,
                patient_id=patient_id,
                file_path=dicom_path,
            )
            logger.debug(f"成功读取元数据: study_uid={study_uid}, modality={modality}")
            return metadata

        except Exception as e:
            logger.error(f"读取 DICOM 元数据失败 {dicom_path}: {e}")
            return None

    def read_batch(self, dicom_paths: list[str]) -> list[DicomMetadata]:
        """批量读取 DICOM 文件元数据

        Args:
            dicom_paths: DICOM 文件路径列表

        Returns:
            成功读取的 DicomMetadata 对象列表
        """
        results = []
        for path in dicom_paths:
            metadata = self.read_metadata(path)
            if metadata is not None:
                results.append(metadata)
        logger.info(f"批量读取完成: {len(results)}/{len(dicom_paths)} 成功")
        return results


def validate_dicom(dicom_path: str) -> bool:
    """验证 DICOM 文件格式有效性

    Args:
        dicom_path: DICOM 文件路径

    Returns:
        True 表示有效 DICOM 文件，False 表示无效
    """
    path = Path(dicom_path)
    if not path.exists():
        logger.error(f"文件不存在: {dicom_path}")
        return False

    try:
        import pydicom
        ds = pydicom.dcmread(dicom_path)
        has_study_uid = hasattr(ds, "StudyInstanceUID") and bool(ds.StudyInstanceUID)
        if not has_study_uid:
            logger.warning(f"DICOM 文件缺少 StudyInstanceUID: {dicom_path}")
            return False
        return True
    except Exception as e:
        logger.error(f"DICOM 格式验证失败 {dicom_path}: {e}")
        return False


def get_series_groups(metadata_list: list[DicomMetadata]) -> dict[str, list[DicomMetadata]]:
    """按 series_uid 分组 DICOM 元数据

    Args:
        metadata_list: DicomMetadata 列表

    Returns:
        以 series_uid 为键的分组字典
    """
    groups: dict[str, list[DicomMetadata]] = {}
    for meta in metadata_list:
        if meta.series_uid not in groups:
            groups[meta.series_uid] = []
        groups[meta.series_uid].append(meta)
    return groups


@dataclass
class DicomSliceMetadata:
    """DICOM 影像切片元数据结构"""
    slice_index: int
    slice_location: Optional[str]
    slice_number: Optional[int]
    image_position: Optional[str]
    image_orientation: Optional[str]
    pixel_spacing: Optional[str]
    file_path: str


class DicomSliceIterator:
    """遍历 DICOM 影像的所有切片（适用于 CT/MRI 等多切片序列）"""

    def __init__(self, series_metadata: list[DicomMetadata]):
        """初始化切片遍历器

        Args:
            series_metadata: 同一 series_uid 的 DicomMetadata 列表
        """
        self.series_metadata = series_metadata
        self._sorted_cache: Optional[list[DicomMetadata]] = None

    def _sort_slices(self) -> list[DicomMetadata]:
        """按切片位置/序号排序切片"""
        if self._sorted_cache is not None:
            return self._sorted_cache

        def get_sort_key(meta: DicomMetadata) -> tuple:
            try:
                ds = pydicom.dcmread(meta.file_path)
                loc = getattr(ds, "SliceLocation", None)
                num = getattr(ds, "InstanceNumber", None)
                if loc is not None and num is not None:
                    return (float(loc), int(num))
                elif num is not None:
                    return (0, int(num))
                else:
                    return (0, 0)
            except Exception:
                return (0, 0)

        sorted_meta = sorted(self.series_metadata, key=get_sort_key)
        self._sorted_cache = sorted_meta
        return sorted_meta

    def iter_slices(self):
        """迭代器：逐个返回切片元数据"""
        for i, meta in enumerate(self._sort_slices()):
            slice_meta = get_slice_metadata(meta.file_path)
            if slice_meta:
                yield slice_meta

    def __len__(self) -> int:
        """返回切片总数"""
        return len(self._sort_slices())

    def get_slice(self, index: int) -> Optional[DicomSliceMetadata]:
        """获取指定索引的切片"""
        sorted_slices = self._sort_slices()
        if 0 <= index < len(sorted_slices):
            return get_slice_metadata(sorted_slices[index].file_path)
        return None


def get_slice_metadata(dicom_path: str) -> Optional[DicomSliceMetadata]:
    """读取单个切片的详细元数据

    Args:
        dicom_path: DICOM 文件路径

    Returns:
        DicomSliceMetadata 对象，读取失败时返回 None
    """
    try:
        import pydicom
    except ImportError:
        logger.error("pydicom 未安装")
        return None

    try:
        ds = pydicom.dcmread(dicom_path)

        slice_index = getattr(ds, "InstanceNumber", 0)
        slice_location = str(getattr(ds, "SliceLocation", "") or "")
        slice_number = getattr(ds, "InstanceNumber", None)
        image_position = str(getattr(ds, "ImagePositionPatient", "") or "")
        image_orientation = str(getattr(ds, "ImageOrientationPatient", "") or "")
        pixel_spacing = str(getattr(ds, "PixelSpacing", "") or "")

        return DicomSliceMetadata(
            slice_index=int(slice_index) if slice_index else 0,
            slice_location=slice_location or None,
            slice_number=int(slice_number) if slice_number else None,
            image_position=image_position or None,
            image_orientation=image_orientation or None,
            pixel_spacing=pixel_spacing or None,
            file_path=dicom_path,
        )
    except Exception as e:
        logger.warning(f"读取切片元数据失败 {dicom_path}: {e}")
        return None


class DicomSeriesCollector:
    """将同一 series_uid 的所有切片聚合为完整系列"""

    def __init__(self, metadata_list: list[DicomMetadata]):
        """初始化系列收集器

        Args:
            metadata_list: DicomMetadata 列表（可来自多个 series）
        """
        self.metadata_list = metadata_list
        self._series_groups: Optional[dict[str, list[DicomMetadata]]] = None

    def collect(self) -> dict[str, DicomSliceIterator]:
        """按 series_uid 分组并返回切片刻画器

        Returns:
            以 series_uid 为键、DicomSliceIterator 为值的字典
        """
        if self._series_groups is None:
            self._series_groups = get_series_groups(self.metadata_list)

        result = {}
        for series_uid, meta_list in self._series_groups.items():
            result[series_uid] = DicomSliceIterator(meta_list)
        logger.info(f"系列收集完成: {len(result)} 个系列")
        return result

    def get_series_info(self, series_uid: str) -> dict:
        """获取指定系列的详细信息

        Args:
            series_uid: 系列 UID

        Returns:
            包含切片数量、模态等信息字典
        """
        if self._series_groups is None:
            self._collect()

        if series_uid not in self._series_groups:
            return {}

        meta_list = self._series_groups[series_uid]
        modalities = set(getattr(m, "modality", "") for m in meta_list)

        return {
            "series_uid": series_uid,
            "slice_count": len(meta_list),
            "modalities": list(modalities),
            "patient_ids": list(set(getattr(m, "patient_id", "") for m in meta_list)),
        }

    def _collect(self) -> dict[str, list[DicomMetadata]]:
        """内部：执行分组收集"""
        self._series_groups = get_series_groups(self.metadata_list)
        return self._series_groups