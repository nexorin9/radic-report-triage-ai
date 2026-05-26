"""病灶检测模拟器 - 模拟病灶检测模型，接受影像切片路径，返回病灶检测结论JSON。

提供：
- LesionDetectorSimulator：模拟病灶检测
- ONNXInferenceAdapter：ONNX推理适配器（降级路径）
- generate_lesion_result：基于切片元数据生成模拟病灶
- load_lesion_db：加载病灶类型、部位加权表配置
"""

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _check_onnx_available() -> bool:
    """检查 onnxruntime 是否可用"""
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


ONNX_AVAILABLE = _check_onnx_available()


# === 病灶检测结果数据结构 ===

@dataclass
class LesionResult:
    """病灶检测结果数据结构"""
    study_uid: str
    series_uid: str
    slice_index: int
    lesion_coordinates: list  # [x, y, z] 或 [col, row]
    lesion_type: str  # 病灶类型：nodule/mass/calcification/cyst/fibrosis/other
    lesion_confidence: float  # 置信度 [0, 1]
    body_location: str  # 部位：upper_lung/lower_lung/liver/kidney/other
    detection_time: str  # 检测时间 ISO格式
    is_detected: bool  # 是否检测到病灶
    raw_data: Optional[dict] = None

    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            "study_uid": self.study_uid,
            "series_uid": self.series_uid,
            "slice_index": self.slice_index,
            "lesion_coordinates": self.lesion_coordinates,
            "lesion_type": self.lesion_type,
            "lesion_confidence": self.lesion_confidence,
            "body_location": self.body_location,
            "detection_time": self.detection_time,
            "is_detected": self.is_detected,
        }


# === 病灶类型配置 ===

DEFAULT_LESION_DB = {
    "lesion_types": [
        {"name": "nodule", "weight": 0.3, "description": "肺结节"},
        {"name": "mass", "weight": 0.2, "description": "肿块"},
        {"name": "calcification", "weight": 0.15, "description": "钙化灶"},
        {"name": "cyst", "weight": 0.15, "description": "囊肿"},
        {"name": "fibrosis", "weight": 0.1, "description": "纤维化"},
        {"name": "consolidation", "weight": 0.05, "description": "实变"},
        {"name": "other", "weight": 0.05, "description": "其他异常"},
    ],
    "body_locations": [
        {"name": "upper_lung", "weight": 0.25, "description": "肺上叶"},
        {"name": "middle_lung", "weight": 0.25, "description": "肺中叶"},
        {"name": "lower_lung", "weight": 0.2, "description": "肺下叶"},
        {"name": "liver", "weight": 0.1, "description": "肝脏"},
        {"name": "kidney", "weight": 0.1, "description": "肾脏"},
        {"name": "other", "weight": 0.1, "description": "其他部位"},
    ],
    "base_detection_rate": 0.15,  # 基础病灶检出率
    "high_confidence_threshold": 0.7,
}


# === 病灶数据库加载 ===

def load_lesion_db(config_path: Optional[str] = None) -> dict:
    """加载病灶类型、部位加权表配置

    Args:
        config_path: 配置文件路径，如果为 None 则使用默认配置

    Returns:
        病灶配置字典
    """
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                logger.info(f"从配置文件加载病灶库: {config_path}")
                return config
            except Exception as e:
                logger.warning(f"加载配置文件失败，使用默认配置: {e}")

    logger.info("使用默认病灶库配置")
    return DEFAULT_LESION_DB.copy()


def get_lesion_type_by_weight(lesion_db: dict, random_obj: random.Random) -> tuple[str, float]:
    """根据权重随机选择病灶类型

    Args:
        lesion_db: 病灶配置字典
        random_obj: 随机对象（用于控制种子）

    Returns:
        (病灶类型名称, 权重) 元组
    """
    types = lesion_db.get("lesion_types", DEFAULT_LESION_DB["lesion_types"])
    weights = [t["weight"] for t in types]
    selected = random_obj.choices(types, weights=weights, k=1)[0]
    return selected["name"], selected["weight"]


def get_body_location_by_weight(lesion_db: dict, random_obj: random.Random) -> tuple[str, float]:
    """根据权重随机选择部位

    Args:
        lesion_db: 病灶配置字典
        random_obj: 随机对象（用于控制种子）

    Returns:
        (部位名称, 权重) 元组
    """
    locations = lesion_db.get("body_locations", DEFAULT_LESION_DB["body_locations"])
    weights = [loc["weight"] for loc in locations]
    selected = random_obj.choices(locations, weights=weights, k=1)[0]
    return selected["name"], selected["weight"]


# === 病灶检测模拟器 ===

class LesionDetectorSimulator:
    """模拟病灶检测模型"""

    def __init__(
        self,
        lesion_db: Optional[dict] = None,
        seed: Optional[int] = None,
        config_path: Optional[str] = None,
        model_path: Optional[str] = None,
    ):
        """初始化病灶检测模拟器

        Args:
            lesion_db: 病灶配置字典，None 时使用默认配置
            seed: 随机种子，用于确保可复现；None 时使用系统时间
            config_path: 配置文件路径，优先级高于 lesion_db
            model_path: ONNX 模型路径（可选），存在时优先使用真实推理
        """
        # 配置加载优先级：config_path > lesion_db > 默认
        if config_path is not None or lesion_db is None:
            self.lesion_db = load_lesion_db(config_path)
        else:
            self.lesion_db = lesion_db

        self.seed = seed
        self.random = random.Random(seed)
        self.model_path = model_path

        # 初始化 ONNX 适配器（如果提供模型路径）
        self.onnx_adapter: Optional[ONNXInferenceAdapter] = None
        if model_path:
            self.onnx_adapter = ONNXInferenceAdapter(model_path)

        logger.info(
            f"病灶检测模拟器初始化: seed={seed}, "
            f"base_rate={self.lesion_db.get('base_detection_rate', 0.15)}, "
            f"model_path={model_path}"
        )

    def detect(self, slice_path: str, study_uid: str = "", series_uid: str = "") -> Optional[LesionResult]:
        """对单个切片进行病灶检测

        Args:
            slice_path: 切片文件路径
            study_uid: 研究UID（用于结果关联）
            series_uid: 系列UID（用于结果关联）

        Returns:
            LesionResult 对象，如果检测失败返回 None
        """
        from src.dicom_reader import get_slice_metadata

        # 读取切片元数据
        slice_meta = get_slice_metadata(slice_path)
        if slice_meta is None:
            logger.warning(f"读取切片元数据失败，跳过检测: {slice_path}")
            return None

        # 生成模拟病灶结果
        result = self.generate_lesion_result(
            slice_metadata=slice_meta,
            study_uid=study_uid,
            series_uid=series_uid,
        )

        return result

    def detect_batch(self, slice_paths: list[str], study_uid: str = "", series_uid: str = "") -> list[LesionResult]:
        """批量检测多个切片

        Args:
            slice_paths: 切片路径列表
            study_uid: 研究UID
            series_uid: 系列UID

        Returns:
            LesionResult 对象列表
        """
        results = []
        for path in slice_paths:
            result = self.detect(path, study_uid, series_uid)
            if result is not None:
                results.append(result)

        logger.info(f"批量检测完成: {len(results)}/{len(slice_paths)} 个切片检测到病灶")
        return results

    def generate_lesion_result(
        self,
        slice_metadata,
        study_uid: str = "",
        series_uid: str = "",
    ) -> LesionResult:
        """基于切片元数据生成可信的模拟病灶

        Args:
            slice_metadata: DicomSliceMetadata 对象
            study_uid: 研究UID
            series_uid: 系列UID

        Returns:
            LesionResult 对象
        """
        import datetime

        # 决定是否检测到病灶（基于基础检出率）
        base_rate = self.lesion_db.get("base_detection_rate", DEFAULT_LESION_DB["base_detection_rate"])
        is_detected = self.random.random() < base_rate

        if not is_detected:
            # 未检测到病灶
            return LesionResult(
                study_uid=study_uid,
                series_uid=series_uid,
                slice_index=slice_metadata.slice_index,
                lesion_coordinates=[],
                lesion_type="none",
                lesion_confidence=0.0,
                body_location="none",
                detection_time=datetime.datetime.now().isoformat(),
                is_detected=False,
            )

        # 检测到病灶，生成模拟结果
        lesion_type, _ = get_lesion_type_by_weight(self.lesion_db, self.random)
        body_location, _ = get_body_location_by_weight(self.lesion_db, self.random)

        # 生成病灶坐标（基于切片位置信息）
        coordinates = self._generate_coordinates(slice_metadata)

        # 生成置信度（病灶类型影响基础置信度）
        base_confidence = self.random.uniform(0.5, 0.95)
        lesion_confidence = min(base_confidence, 1.0)

        result = LesionResult(
            study_uid=study_uid,
            series_uid=series_uid,
            slice_index=slice_metadata.slice_index,
            lesion_coordinates=coordinates,
            lesion_type=lesion_type,
            lesion_confidence=lesion_confidence,
            body_location=body_location,
            detection_time=datetime.datetime.now().isoformat(),
            is_detected=True,
        )

        return result

    def _generate_coordinates(self, slice_metadata) -> list:
        """生成模拟病灶坐标

        Args:
            slice_metadata: DicomSliceMetadata 对象

        Returns:
            [x, y, z] 格式的坐标列表
        """
        # 基于切片位置信息生成合理坐标
        slice_loc = slice_metadata.slice_location
        if slice_loc:
            try:
                base_z = float(slice_loc)
            except (ValueError, TypeError):
                base_z = self.random.uniform(-100, 100)
        else:
            base_z = self.random.uniform(-100, 100)

        # 生成 x, y 坐标（在常见影像范围内）
        x = self.random.uniform(-150, 150)
        y = self.random.uniform(-150, 150)

        return [round(x, 2), round(y, 2), round(base_z, 2)]

    def set_seed(self, seed: int):
        """设置随机种子

        Args:
            seed: 随机种子值
        """
        self.seed = seed
        self.random = random.Random(seed)
        logger.info(f"随机种子已更新: {seed}")


# === ONNX 推理适配器 ===

class ONNXInferenceAdapter:
    """ONNX 推理适配器，当 ONNX 模型文件存在时切换到真实推理"""

    def __init__(self, model_path: Optional[str] = None, providers: Optional[list] = None):
        """初始化 ONNX 推理适配器

        Args:
            model_path: ONNX 模型文件路径
            providers: 推理提供者列表，默认为 ['CPUExecutionProvider']
        """
        self.model_path = model_path
        self.providers = providers or ['CPUExecutionProvider']
        self.session = None
        self._loaded = False

        if model_path and not ONNX_AVAILABLE:
            logger.warning(
                "onnxruntime 未安装，ONNX 推理不可用。"
                "请运行: pip install onnxruntime"
            )
            return

        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path: str) -> bool:
        """加载 ONNX 模型

        Args:
            model_path: 模型文件路径

        Returns:
            是否加载成功
        """
        if not ONNX_AVAILABLE:
            logger.warning("onnxruntime 未安装，无法加载模型")
            return False

        try:
            import onnxruntime
            path = Path(model_path)
            if not path.exists():
                logger.warning(f"ONNX 模型文件不存在: {model_path}")
                return False

            self.session = onnxruntime.InferenceSession(
                str(path),
                providers=self.providers,
            )
            self._loaded = True
            logger.info(f"ONNX 模型加载成功: {model_path}")
            return True
        except Exception as e:
            logger.warning(f"ONNX 模型加载失败: {e}")
            self._loaded = False
            return False

    def predict(self, input_data: dict) -> Optional[dict]:
        """使用 ONNX 模型进行预测

        Args:
            input_data: 输入数据字典

        Returns:
            预测结果字典，失败返回 None
        """
        if not self._loaded or self.session is None:
            logger.warning("ONNX 模型未加载，无法进行预测")
            return None

        try:
            # 获取模型的输入名称
            input_names = [inp.name for inp in self.session.get_inputs()]
            output_names = [out.name for out in self.session.get_outputs()]

            # 构建输入字典
            feed_dict = {}
            for name in input_names:
                if name in input_data:
                    feed_dict[name] = input_data[name]
                else:
                    logger.warning(f"缺少模型输入: {name}")
                    return None

            # 执行推理
            outputs = self.session.run(output_names, feed_dict)

            # 构建输出字典
            result = {}
            for name, output in zip(output_names, outputs):
                result[name] = output

            return result
        except Exception as e:
            logger.warning(f"ONNX 推理失败: {e}")
            return None

    def is_loaded(self) -> bool:
        """检查模型是否已加载

        Returns:
            是否已加载
        """
        return self._loaded

    @property
    def available(self) -> bool:
        """ONNX 推理是否可用（已加载且 onnxruntime 可用）"""
        return ONNX_AVAILABLE and self._loaded


# === 降级检测函数 ===

def detect_with_fallback(
    slice_path: str,
    model_path: Optional[str] = None,
    seed: Optional[int] = None,
    config_path: Optional[str] = None,
) -> Optional[LesionResult]:
    """使用降级策略进行病灶检测

    优先尝试 ONNX 推理，失败时降级到模拟器

    Args:
        slice_path: 切片文件路径
        model_path: ONNX 模型路径（可选）
        seed: 随机种子（用于模拟器）
        config_path: 配置文件路径

    Returns:
        LesionResult 对象
    """
    # 尝试 ONNX 推理
    if model_path:
        adapter = ONNXInferenceAdapter(model_path)
        if adapter.is_loaded():
            logger.info(f"使用 ONNX 模型推理: {model_path}")
            # TODO: 当有真实 ONNX 模型时，实现真实的推理逻辑
            # 目前版本暂无真实模型，降级到模拟器
            logger.info("当前版本无真实 ONNX 模型，降级到模拟器")

    # 降级到模拟器
    logger.info("使用模拟器进行病灶检测")
    return simulate_lesion_detection(slice_path, seed=seed, config_path=config_path)


# === 便捷函数 ===

def simulate_lesion_detection(
    slice_path: str,
    seed: Optional[int] = None,
    config_path: Optional[str] = None,
) -> Optional[LesionResult]:
    """便捷函数：对单个切片进行模拟病灶检测

    Args:
        slice_path: 切片文件路径
        seed: 随机种子
        config_path: 配置文件路径

    Returns:
        LesionResult 对象
    """
    simulator = LesionDetectorSimulator(seed=seed, config_path=config_path)
    return simulator.detect(slice_path)


def get_high_confidence_lesions(
    results: list[LesionResult],
    threshold: float = 0.7,
) -> list[LesionResult]:
    """筛选高置信度病灶检测结果

    Args:
        results: LesionResult 列表
        threshold: 置信度阈值（默认 0.7）

    Returns:
        高于阈值的结果列表
    """
    return [r for r in results if r.is_detected and r.lesion_confidence >= threshold]


def filter_lesions_by_type(
    results: list[LesionResult],
    lesion_type: str,
) -> list[LesionResult]:
    """按病灶类型筛选

    Args:
        results: LesionResult 列表
        lesion_type: 病灶类型名称

    Returns:
        匹配的结果列表
    """
    return [r for r in results if r.is_detected and r.lesion_type == lesion_type]


def filter_lesions_by_location(
    results: list[LesionResult],
    body_location: str,
) -> list[LesionResult]:
    """按部位筛选

    Args:
        results: LesionResult 列表
        body_location: 部位名称

    Returns:
        匹配的结果列表
    """
    return [r for r in results if r.is_detected and r.body_location == body_location]