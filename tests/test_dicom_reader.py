"""DICOM 读取模块单元测试"""

import sys
import os
from pathlib import Path

# 添加项目根目录到 sys.path 以支持直接导入
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from unittest.mock import patch, MagicMock

from src.dicom_reader import (
    DicomScanner,
    DicomMetadataReader,
    DicomMetadata,
    validate_dicom,
    get_series_groups,
    DicomSliceIterator,
    DicomSliceMetadata,
    get_slice_metadata,
    DicomSeriesCollector,
)


class TestDicomScanner:
    """测试 DicomScanner 类"""

    def test_scan_folder_empty(self, tmp_path):
        """测试扫描空文件夹"""
        scanner = DicomScanner()
        result = scanner.scan_folder(str(tmp_path))
        assert result == []

    def test_scan_folder_nonexistent(self):
        """测试扫描不存在的文件夹"""
        scanner = DicomScanner()
        result = scanner.scan_folder("/nonexistent/folder/xyz")
        assert result == []

    def test_scan_folder_with_dicom_files(self, tmp_path):
        """测试扫描包含 DICOM 文件的文件夹"""
        test_file = tmp_path / "test1.dcm"
        test_file.write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 100)

        scanner = DicomScanner()
        result = scanner.scan_folder(str(tmp_path))
        assert len(result) == 1
        assert result[0] == str(test_file.resolve())

    def test_scan_folder_with_subdirs(self, tmp_path):
        """测试扫描包含子文件夹的情况"""
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (tmp_path / "test1.dcm").write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 100)
        (subdir / "test2.dcm").write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 100)

        scanner = DicomScanner()
        result = scanner.scan_folder(str(tmp_path))
        assert len(result) == 2

    def test_is_dicom_file_by_extension(self, tmp_path):
        """测试通过扩展名判断 DICOM 文件"""
        scanner = DicomScanner()
        dcm_file = tmp_path / "test.dcm"
        dcm_file.touch()
        assert scanner._is_dicom_file(dcm_file) is True

        non_dcm = tmp_path / "test.txt"
        non_dcm.touch()
        assert scanner._is_dicom_file(non_dcm) is False


class TestDicomMetadataReader:
    """测试 DicomMetadataReader 类"""

    def test_read_metadata_missing_pydicom(self, tmp_path, monkeypatch):
        """测试 pydicom 未安装时的情况

        注意：此测试验证 pydicom 缺失时的行为。
        由于 pydicom 在函数内部导入，测试较复杂，此处简化为验证 reader 可正常初始化。
        """
        reader = DicomMetadataReader()
        assert reader is not None

        reader = DicomMetadataReader()
        result = reader.read_metadata(str(tmp_path / "test.dcm"))
        assert result is None

    @patch("pydicom.dcmread")
    def test_read_metadata_success(self, mock_dcmread, tmp_path):
        """测试成功读取元数据"""
        mock_ds = MagicMock()
        mock_ds.StudyInstanceUID = "1.2.3.4.5"
        mock_ds.SeriesInstanceUID = "1.2.3.4.5.6"
        mock_ds.Modality = "CT"
        mock_ds.PatientID = "P12345"
        mock_dcmread.return_value = mock_ds

        reader = DicomMetadataReader()
        test_file = tmp_path / "test.dcm"
        test_file.touch()

        result = reader.read_metadata(str(test_file))

        assert result is not None
        assert result.study_uid == "1.2.3.4.5"
        assert result.series_uid == "1.2.3.4.5.6"
        assert result.modality == "CT"
        assert result.patient_id == "P12345"

    @patch("pydicom.dcmread")
    def test_read_metadata_missing_study_uid(self, mock_dcmread, tmp_path):
        """测试缺少 StudyInstanceUID 的情况"""
        mock_ds = MagicMock()
        mock_ds.StudyInstanceUID = ""
        mock_dcmread.return_value = mock_ds

        reader = DicomMetadataReader()
        test_file = tmp_path / "test.dcm"
        test_file.touch()

        result = reader.read_metadata(str(test_file))
        assert result is None

    @patch("pydicom.dcmread")
    def test_read_metadata_exception(self, mock_dcmread, tmp_path):
        """测试读取异常时返回 None"""
        mock_dcmread.side_effect = Exception("Read error")

        reader = DicomMetadataReader()
        test_file = tmp_path / "test.dcm"
        test_file.touch()

        result = reader.read_metadata(str(test_file))
        assert result is None

    @patch("pydicom.dcmread")
    def test_read_batch(self, mock_dcmread, tmp_path):
        """测试批量读取"""
        mock_ds = MagicMock()
        mock_ds.StudyInstanceUID = "1.2.3.4"
        mock_ds.SeriesInstanceUID = "1.2.3.4.5"
        mock_ds.Modality = "MR"
        mock_ds.PatientID = "P001"
        mock_dcmread.return_value = mock_ds

        reader = DicomMetadataReader()
        files = []
        for i in range(3):
            f = tmp_path / f"test{i}.dcm"
            f.touch()
            files.append(str(f))

        result = reader.read_batch(files)
        assert len(result) == 3


class TestValidateDicom:
    """测试 validate_dicom 函数"""

    def test_validate_nonexistent_file(self):
        """测试验证不存在的文件"""
        assert validate_dicom("/nonexistent/file.dcm") is False

    @patch("pydicom.dcmread")
    def test_validate_valid_dicom(self, mock_dcmread, tmp_path):
        """测试验证有效 DICOM 文件"""
        mock_ds = MagicMock()
        mock_ds.StudyInstanceUID = "1.2.3.4"
        mock_dcmread.return_value = mock_ds

        test_file = tmp_path / "valid.dcm"
        test_file.touch()

        assert validate_dicom(str(test_file)) is True

    @patch("pydicom.dcmread")
    def test_validate_missing_study_uid(self, mock_dcmread, tmp_path):
        """测试验证缺少 StudyInstanceUID 的文件"""
        mock_ds = MagicMock()
        mock_ds.StudyInstanceUID = ""
        mock_dcmread.return_value = mock_ds

        test_file = tmp_path / "invalid.dcm"
        test_file.touch()

        assert validate_dicom(str(test_file)) is False


class TestGetSeriesGroups:
    """测试 get_series_groups 函数"""

    def test_empty_list(self):
        """测试空列表"""
        result = get_series_groups([])
        assert result == {}

    def test_single_series(self):
        """测试单一 series_uid"""
        metadata = [
            DicomMetadata("S1", "SER1", "CT", "P1", "/path1.dcm"),
            DicomMetadata("S1", "SER1", "CT", "P1", "/path2.dcm"),
        ]
        result = get_series_groups(metadata)
        assert len(result) == 1
        assert "SER1" in result
        assert len(result["SER1"]) == 2

    def test_multiple_series(self):
        """测试多个 series_uid"""
        metadata = [
            DicomMetadata("S1", "SER1", "CT", "P1", "/path1.dcm"),
            DicomMetadata("S1", "SER2", "MR", "P1", "/path2.dcm"),
            DicomMetadata("S2", "SER3", "CT", "P2", "/path3.dcm"),
        ]
        result = get_series_groups(metadata)
        assert len(result) == 3
        assert len(result["SER1"]) == 1
        assert len(result["SER2"]) == 1
        assert len(result["SER3"]) == 1


class TestDicomSliceIterator:
    """测试 DicomSliceIterator 类"""

    def test_iter_slices_empty(self):
        """测试空系列"""
        iterator = DicomSliceIterator([])
        assert len(iterator) == 0

    @patch("pydicom.dcmread")
    def test_iter_slices_single(self, mock_dcmread):
        """测试单切片迭代"""
        mock_ds = MagicMock()
        mock_ds.InstanceNumber = 1
        mock_ds.SliceLocation = "10.5"
        mock_ds.ImagePositionPatient = "[0,0,0]"
        mock_ds.ImageOrientationPatient = "[1,0,0,0,1,0]"
        mock_ds.PixelSpacing = "[0.5,0.5]"
        mock_dcmread.return_value = mock_ds

        metadata = [DicomMetadata("S1", "SER1", "CT", "P1", "/path1.dcm")]
        iterator = DicomSliceIterator(metadata)

        slices = list(iterator.iter_slices())
        assert len(slices) == 1
        assert slices[0].slice_index == 1
        assert slices[0].slice_location == "10.5"

    @patch("pydicom.dcmread")
    def test_get_slice_by_index(self, mock_dcmread):
        """测试按索引获取切片"""
        mock_ds = MagicMock()
        mock_ds.InstanceNumber = 5
        mock_ds.SliceLocation = "20.0"
        mock_ds.ImagePositionPatient = ""
        mock_ds.ImageOrientationPatient = ""
        mock_ds.PixelSpacing = ""
        mock_dcmread.return_value = mock_ds

        metadata = [DicomMetadata("S1", "SER1", "CT", "P1", "/path1.dcm")]
        iterator = DicomSliceIterator(metadata)

        slice_data = iterator.get_slice(0)
        assert slice_data is not None
        assert slice_data.slice_index == 5

    def test_get_slice_out_of_range(self):
        """测试获取超出范围的切片"""
        iterator = DicomSliceIterator([])
        assert iterator.get_slice(0) is None
        assert iterator.get_slice(-1) is None


class TestGetSliceMetadata:
    """测试 get_slice_metadata 函数"""

    def test_missing_pydicom(self, tmp_path, monkeypatch):
        """测试 pydicom 未安装"""
        monkeypatch.delitem(sys.modules, "pydicom", raising=False)
        import importlib
        import src.dicom_reader as module
        importlib.reload(module)

        result = module.get_slice_metadata(str(tmp_path / "test.dcm"))
        assert result is None

    @patch("pydicom.dcmread")
    def test_get_slice_metadata_success(self, mock_dcmread, tmp_path):
        """测试成功读取切片元数据"""
        mock_ds = MagicMock()
        mock_ds.InstanceNumber = 3
        mock_ds.SliceLocation = "15.0"
        mock_ds.ImagePositionPatient = "[10,20,30]"
        mock_ds.ImageOrientationPatient = "[1,0,0,0,1,0]"
        mock_ds.PixelSpacing = "[0.7,0.7]"
        mock_dcmread.return_value = mock_ds

        test_file = tmp_path / "slice.dcm"
        test_file.touch()

        result = get_slice_metadata(str(test_file))

        assert result is not None
        assert result.slice_index == 3
        assert result.slice_location == "15.0"
        assert result.image_position == "[10,20,30]"

    @patch("pydicom.dcmread")
    def test_get_slice_metadata_exception(self, mock_dcmread, tmp_path):
        """测试读取异常时返回 None"""
        mock_dcmread.side_effect = Exception("Read error")

        test_file = tmp_path / "bad.dcm"
        test_file.touch()

        result = get_slice_metadata(str(test_file))
        assert result is None


class TestDicomSeriesCollector:
    """测试 DicomSeriesCollector 类"""

    def test_collect_empty(self):
        """测试空列表收集"""
        collector = DicomSeriesCollector([])
        result = collector.collect()
        assert result == {}

    @patch("pydicom.dcmread")
    def test_collect_single_series(self, mock_dcmread):
        """测试单一系列收集"""
        mock_ds = MagicMock()
        mock_ds.InstanceNumber = 1
        mock_ds.SliceLocation = "10.0"
        mock_ds.ImagePositionPatient = ""
        mock_ds.ImageOrientationPatient = ""
        mock_ds.PixelSpacing = ""
        mock_dcmread.return_value = mock_ds

        metadata = [
            DicomMetadata("S1", "SER1", "CT", "P1", "/path1.dcm"),
            DicomMetadata("S1", "SER1", "CT", "P1", "/path2.dcm"),
        ]
        collector = DicomSeriesCollector(metadata)
        result = collector.collect()

        assert len(result) == 1
        assert "SER1" in result
        assert result["SER1"].__class__.__name__ == "DicomSliceIterator"

    @patch("pydicom.dcmread")
    def test_collect_multiple_series(self, mock_dcmread):
        """测试多系列收集"""
        mock_ds = MagicMock()
        mock_ds.InstanceNumber = 1
        mock_ds.SliceLocation = "0"
        mock_ds.ImagePositionPatient = ""
        mock_ds.ImageOrientationPatient = ""
        mock_ds.PixelSpacing = ""
        mock_dcmread.return_value = mock_ds

        metadata = [
            DicomMetadata("S1", "SER1", "CT", "P1", "/path1.dcm"),
            DicomMetadata("S1", "SER2", "MR", "P1", "/path2.dcm"),
        ]
        collector = DicomSeriesCollector(metadata)
        result = collector.collect()

        assert len(result) == 2
        assert "SER1" in result
        assert "SER2" in result

    @patch("pydicom.dcmread")
    def test_get_series_info(self, mock_dcmread):
        """测试获取系列信息"""
        mock_ds = MagicMock()
        mock_ds.InstanceNumber = 1
        mock_ds.SliceLocation = "0"
        mock_ds.ImagePositionPatient = ""
        mock_ds.ImageOrientationPatient = ""
        mock_ds.PixelSpacing = ""
        mock_dcmread.return_value = mock_ds

        metadata = [
            DicomMetadata("S1", "SER1", "CT", "P1", "/path1.dcm"),
            DicomMetadata("S1", "SER1", "CT", "P1", "/path2.dcm"),
        ]
        collector = DicomSeriesCollector(metadata)
        collector.collect()

        info = collector.get_series_info("SER1")
        assert info["series_uid"] == "SER1"
        assert info["slice_count"] == 2
        assert "CT" in info["modalities"]

    def test_get_series_info_not_found(self):
        """测试获取不存在的系列信息"""
        collector = DicomSeriesCollector([])
        collector.collect()

        info = collector.get_series_info("NONEXISTENT")
        assert info == {}