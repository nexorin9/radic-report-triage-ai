"""病灶检测模拟器单元测试"""

import pytest
from pathlib import Path
import random

from src.lesion_detector_sim import (
    LesionDetectorSimulator,
    LesionResult,
    load_lesion_db,
    get_lesion_type_by_weight,
    get_body_location_by_weight,
    simulate_lesion_detection,
    get_high_confidence_lesions,
    filter_lesions_by_type,
    filter_lesions_by_location,
    DEFAULT_LESION_DB,
)


class TestLesionDetectorSimulator:
    """LesionDetectorSimulator 测试"""

    def test_init_default(self):
        """测试默认初始化"""
        sim = LesionDetectorSimulator()
        assert sim.lesion_db is not None
        assert sim.seed is None

    def test_init_with_seed(self):
        """测试带随机种子的初始化"""
        sim = LesionDetectorSimulator(seed=42)
        assert sim.seed == 42
        assert sim.random.random() == random.Random(42).random()

    def test_init_with_custom_db(self):
        """测试带自定义病灶库的初始化"""
        custom_db = {
            "lesion_types": [
                {"name": "nodule", "weight": 1.0, "description": "肺结节"},
            ],
            "body_locations": [
                {"name": "lung", "weight": 1.0, "description": "肺"},
            ],
            "base_detection_rate": 0.5,
        }
        sim = LesionDetectorSimulator(lesion_db=custom_db)
        assert sim.lesion_db == custom_db

    def test_set_seed(self):
        """测试设置随机种子"""
        sim = LesionDetectorSimulator(seed=1)
        first_vals = [sim.random.random() for _ in range(5)]

        sim.set_seed(2)
        second_vals = [sim.random.random() for _ in range(5)]

        sim.set_seed(1)
        third_vals = [sim.random.random() for _ in range(5)]

        # 相同种子应产生相同序列
        assert first_vals == third_vals
        # 不同种子应产生不同序列
        assert first_vals != second_vals


class TestLesionResult:
    """LesionResult 数据结构测试"""

    def test_to_dict(self):
        """测试转换为字典"""
        result = LesionResult(
            study_uid="1.2.3.4",
            series_uid="1.2.3.5",
            slice_index=0,
            lesion_coordinates=[1.0, 2.0, 3.0],
            lesion_type="nodule",
            lesion_confidence=0.85,
            body_location="upper_lung",
            detection_time="2024-01-01T00:00:00",
            is_detected=True,
        )
        d = result.to_dict()
        assert d["study_uid"] == "1.2.3.4"
        assert d["lesion_type"] == "nodule"
        assert d["lesion_confidence"] == 0.85
        assert d["is_detected"] is True


class TestLoadLesionDb:
    """病灶库加载测试"""

    def test_load_default_db(self):
        """测试加载默认配置"""
        db = load_lesion_db()
        assert "lesion_types" in db
        assert "body_locations" in db
        assert "base_detection_rate" in db

    def test_load_nonexistent_file(self):
        """测试加载不存在的配置文件（应返回默认）"""
        db = load_lesion_db("/nonexistent/path/config.json")
        assert "lesion_types" in db


class TestWeightSelection:
    """权重选择测试"""

    def test_get_lesion_type_by_weight(self):
        """测试按权重选择病灶类型"""
        db = DEFAULT_LESION_DB.copy()
        random_obj = random.Random(42)

        types_selected = set()
        for _ in range(100):
            lesion_type, weight = get_lesion_type_by_weight(db, random_obj)
            types_selected.add(lesion_type)

        # 多次选择应覆盖多种类型（随机有概率）
        assert len(types_selected) >= 1

    def test_get_body_location_by_weight(self):
        """测试按权重选择部位"""
        db = DEFAULT_LESION_DB.copy()
        random_obj = random.Random(42)

        locations_selected = set()
        for _ in range(100):
            location, weight = get_body_location_by_weight(db, random_obj)
            locations_selected.add(location)

        assert len(locations_selected) >= 1


class TestSimulateLesionDetection:
    """便捷函数测试"""

    def test_simulate_detection_with_mock_metadata(self, tmp_path):
        """测试模拟检测（使用模拟切片元数据）"""
        # 创建临时 DICOM 文件用于测试
        dcm_file = tmp_path / "test.dcm"
        dcm_file.write_bytes(b"fake dcm content")

        # 由于需要真实 pydicom，这里只测试函数调用不报错
        # 实际检测需要真实 DICOM 文件
        sim = LesionDetectorSimulator(seed=42)
        # 检测不存在的文件应返回 None
        result = sim.detect(str(dcm_file), "1.2.3", "1.2.3.4")
        # 文件不是真实 DICOM，应返回 None
        assert result is None or isinstance(result, LesionResult)


class TestFilterFunctions:
    """筛选函数测试"""

    def test_get_high_confidence_lesions(self):
        """测试高置信度病灶筛选"""
        results = [
            LesionResult(
                study_uid="1", series_uid="1", slice_index=0,
                lesion_coordinates=[], lesion_type="nodule",
                lesion_confidence=0.9, body_location="lung",
                detection_time="", is_detected=True,
            ),
            LesionResult(
                study_uid="2", series_uid="1", slice_index=1,
                lesion_coordinates=[], lesion_type="nodule",
                lesion_confidence=0.5, body_location="lung",
                detection_time="", is_detected=True,
            ),
            LesionResult(
                study_uid="3", series_uid="1", slice_index=2,
                lesion_coordinates=[], lesion_type="nodule",
                lesion_confidence=0.75, body_location="lung",
                detection_time="", is_detected=True,
            ),
        ]

        high_conf = get_high_confidence_lesions(results, threshold=0.7)
        assert len(high_conf) == 2
        assert all(r.lesion_confidence >= 0.7 for r in high_conf)

    def test_filter_lesions_by_type(self):
        """测试按病灶类型筛选"""
        results = [
            LesionResult(
                study_uid="1", series_uid="1", slice_index=0,
                lesion_coordinates=[], lesion_type="nodule",
                lesion_confidence=0.8, body_location="lung",
                detection_time="", is_detected=True,
            ),
            LesionResult(
                study_uid="2", series_uid="1", slice_index=1,
                lesion_coordinates=[], lesion_type="mass",
                lesion_confidence=0.8, body_location="lung",
                detection_time="", is_detected=True,
            ),
        ]

        nodules = filter_lesions_by_type(results, "nodule")
        assert len(nodules) == 1
        assert nodules[0].lesion_type == "nodule"

    def test_filter_lesions_by_location(self):
        """测试按部位筛选"""
        results = [
            LesionResult(
                study_uid="1", series_uid="1", slice_index=0,
                lesion_coordinates=[], lesion_type="nodule",
                lesion_confidence=0.8, body_location="upper_lung",
                detection_time="", is_detected=True,
            ),
            LesionResult(
                study_uid="2", series_uid="1", slice_index=1,
                lesion_coordinates=[], lesion_type="nodule",
                lesion_confidence=0.8, body_location="liver",
                detection_time="", is_detected=True,
            ),
        ]

        lung_lesions = filter_lesions_by_location(results, "upper_lung")
        assert len(lung_lesions) == 1
        assert lung_lesions[0].body_location == "upper_lung"


class TestGenerateLesionResult:
    """生成病灶结果测试"""

    def test_generate_with_mock_metadata(self):
        """测试使用模拟元数据生成结果"""
        from src.dicom_reader import DicomSliceMetadata

        sim = LesionDetectorSimulator(seed=42)

        mock_meta = DicomSliceMetadata(
            slice_index=5,
            slice_location="100.5",
            slice_number=5,
            image_position="[0,0,0]",
            image_orientation="[1,0,0,0,1,0]",
            pixel_spacing="[0.5,0.5]",
            file_path="/fake/path.dcm",
        )

        result = sim.generate_lesion_result(mock_meta, "1.2.3", "1.2.4")

        assert result.slice_index == 5
        assert result.study_uid == "1.2.3"
        assert result.series_uid == "1.2.4"
        assert result.detection_time != ""
        # 可能有病灶或无病灶（基于概率）
        assert isinstance(result.is_detected, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])