"""FastAPI REST API - 工单查询与状态更新接口。

提供：
- GET /workorders - 列出工单（支持分页、状态过滤）
- GET /workorders/{workorder_id} - 获取单个工单详情
- PATCH /workorders/{workorder_id} - 更新工单状态
- GET /stats - 统计汇总
- GET /health - 健康检查
"""

import json
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RADIC Report Triage AI API",
    description="影像AI报告优先审核触发器 - 工单查询与状态更新API",
    version="1.0.0",
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 默认数据目录
DEFAULT_DATA_DIR = Path("data/output")
DEFAULT_WORKORDERS_FILE = "workorders.json"


# === 数据模型 ===

class WorkorderUpdate(BaseModel):
    """工单更新请求"""
    status: Optional[str] = None
    review_decision: Optional[str] = None
    review_notes: Optional[str] = None


class StatsResponse(BaseModel):
    """统计响应"""
    total: int
    pending: int
    reviewed: int
    high_priority: int
    medium_priority: int
    low_priority: int


# === 辅助函数 ===

def load_workorders(data_dir: Path = DEFAULT_DATA_DIR) -> list[dict]:
    """加载工单数据"""
    workorders_file = data_dir / DEFAULT_WORKORDERS_FILE
    if not workorders_file.exists():
        return []
    try:
        with open(workorders_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []


def save_workorders(workorders: list[dict], data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    """保存工单数据"""
    workorders_file = data_dir / DEFAULT_WORKORDERS_FILE
    try:
        workorders_file.parent.mkdir(parents=True, exist_ok=True)
        with open(workorders_file, "w", encoding="utf-8") as f:
            json.dump(workorders, f, ensure_ascii=False, indent=2)
        return True
    except IOError:
        return False


# === API 路由 ===

@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {"status": "healthy", "service": "radic-report-triage-ai"}


@app.get("/workorders")
async def list_workorders(
    status: Optional[str] = Query(None, description="筛选状态: pending/reviewed/all"),
    limit: int = Query(50, ge=1, le=200, description="限制返回数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
):
    """列出工单（支持分页、状态过滤）"""
    workorders = load_workorders()

    # 状态过滤
    if status and status != "all":
        workorders = [wo for wo in workorders if wo.get("status", "pending") == status]

    # 分页
    total = len(workorders)
    workorders = workorders[offset:offset + limit]

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "workorders": workorders,
    }


@app.get("/workorders/{workorder_id}")
async def get_workorder(workorder_id: str):
    """获取单个工单详情"""
    workorders = load_workorders()

    # 精确匹配或前8位匹配
    for wo in workorders:
        wo_id = wo.get("workorder_id", "")
        if wo_id == workorder_id or wo_id[:8] == workorder_id:
            return wo

    raise HTTPException(status_code=404, detail=f"工单 {workorder_id} 不存在")


@app.patch("/workorders/{workorder_id}")
async def update_workorder(workorder_id: str, update: WorkorderUpdate):
    """更新工单状态"""
    workorders = load_workorders()

    # 查找工单
    found = False
    for wo in workorders:
        wo_id = wo.get("workorder_id", "")
        if wo_id == workorder_id or wo_id[:8] == workorder_id:
            found = True
            # 更新字段
            if update.status is not None:
                wo["status"] = update.status
            if update.review_decision is not None:
                wo["review_decision"] = update.review_decision
            if update.review_notes is not None:
                wo["review_notes"] = update.review_notes
            break

    if not found:
        raise HTTPException(status_code=404, detail=f"工单 {workorder_id} 不存在")

    # 保存更新
    success = save_workorders(workorders)
    if not success:
        raise HTTPException(status_code=500, detail="保存失败")

    return {"message": "更新成功", "workorder_id": workorder_id}


@app.get("/stats")
async def get_stats():
    """统计汇总"""
    workorders = load_workorders()

    total = len(workorders)
    pending = sum(1 for wo in workorders if wo.get("status", "pending") == "pending")
    reviewed = sum(1 for wo in workorders if wo.get("status") == "reviewed")

    high_priority = sum(1 for wo in workorders if wo.get("priority_score", 0) >= 7)
    medium_priority = sum(1 for wo in workorders if 4 <= wo.get("priority_score", 0) < 7)
    low_priority = sum(1 for wo in workorders if wo.get("priority_score", 0) < 4)

    return StatsResponse(
        total=total,
        pending=pending,
        reviewed=reviewed,
        high_priority=high_priority,
        medium_priority=medium_priority,
        low_priority=low_priority,
    )


# === 主程序入口 ===

def run_server(host: str = "0.0.0.0", port: int = 8000):
    """启动API服务器"""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()