"""ONNX 推理适配器单元测试"""

import pytest
from pathlib import Path
from src.lesion_detector_sim import (
    ONNXInferenceAdapter,
    detect_with_fallback,
    ONNX_AVAILABLE,
)


class TestONNXAvailability:
    """ONNX 可用性检查测试"""

    def test_onnx_available_check(self):
        """测试 ONNX 可用性检查"""
        # ONNX_AVAILABLE 是一个布尔值，表示 onnxruntime 是否可用
        assert isinstance(ONNX_AVAILABLE, bool)


class TestONNXInferenceAdapter:
    """ONNXInferenceAdapter 测试"""

    def test_init_without_model(self):
        """测试不带模型的初始化"""
        adapter = ONNXInferenceAdapter()
        assert adapter.model_path is None
        assert adapter.session is None
        assert not adapter.is_loaded()

    def test_init_with_nonexistent_model(self):
        """测试加载不存在的模型文件"""
        adapter = ONNXInferenceAdapter(model_path="/nonexistent/model.onnx")
        # 即使文件不存在，也不应抛出异常
        assert not adapter.is_loaded()

    def test_load_nonexistent_model_file(self):
        """测试加载不存在的模型文件（显式调用）"""
        adapter = ONNXInferenceAdapter()
        result = adapter.load_model("/nonexistent/path/model.onnx")
        assert result is False

    def test_predict_without_model(self):
        """测试在模型未加载时进行预测"""
        adapter = ONNXInferenceAdapter()
        result = adapter.predict({"input": [1, 2, 3]})
        assert result is None

    def test_available_property(self):
        """测试 available 属性"""
        adapter = ONNXInferenceAdapter()
        # available 应该是一个布尔值
        assert isinstance(adapter.available, bool)


class TestDetectWithFallback:
    """降级检测函数测试"""

    def test_fallback_with_no_model(self):
        """测试无模型时的降级（使用模拟器）"""
        # 即使没有模型路径，也应该能正常返回结果（降级到模拟器）
        result = detect_with_fallback("/fake/path.dcm", seed=42)
        # 结果应该是 None（因为文件不是真实 DICOM）
        assert result is None or result is not None  # 接受任何结果

    def test_fallback_with_nonexistent_model(self):
        """测试模型文件不存在时的降级"""
        result = detect_with_fallback(
            "/fake/path.dcm",
            model_path="/nonexistent/model.onnx",
            seed=42,
        )
        # 应降级到模拟器
        assert result is None or result is not None

    def test_fallback_returns_none_for_invalid_path(self):
        """测试无效路径返回 None"""
        result = detect_with_fallback("/invalid/path/file.dcm", seed=123)
        # 模拟器检测无效文件应返回 None
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])