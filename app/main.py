"""GPU 批处理队列调度演练 —— FastAPI 入口。

演练时钟默认从 0 开始，单位为抽象“时钟刻度”（可理解为分钟），
只能通过 /clock/advance 显式推进，作业不会随真实时间自动流转。
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .scheduler import Scheduler, SchedulerError

# 两台节点，每台两张 GPU
scheduler = Scheduler(nodes={"node-a": 2, "node-b": 2})

app = FastAPI(
    title="GPU 批处理队列调度演练",
    version="1.0.0",
    description=(
        "两台各含 2 张 GPU 的节点。作业用卡必须同节点；"
        "队首排不上时公布最早开跑预约，预约时刻不得被后续作业推迟（节点可换）；"
        "后续作业可保守回填提前开跑；在跑作业可申请延长，违反约束则拒绝。"
    ),
)


class SubmitRequest(BaseModel):
    gpus: int = Field(..., gt=0, le=2, description="申请 GPU 数（同一作业必须同节点，单节点 2 卡）")
    duration: int = Field(..., gt=0, description="占卡时长（演练时钟刻度）")


class AdvanceRequest(BaseModel):
    ticks: int = Field(..., gt=0, description="向前推进的时钟刻度数")


class ExtendRequest(BaseModel):
    extra: int = Field(..., gt=0, description="申请延长的时钟刻度数")


@app.post("/jobs", summary="提交作业", status_code=201)
def submit_job(req: SubmitRequest):
    try:
        # 提交与快照取自同一事务点，避免并发的推进改变回包内容
        job, snapshot = scheduler.submit_with_snapshot(gpus=req.gpus, duration=req.duration)
    except SchedulerError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"submitted": job.to_dict(), "snapshot": snapshot}


@app.post("/clock/advance", summary="推进演练时钟")
def advance_clock(req: AdvanceRequest):
    try:
        # 回包的 clock 与 snapshot 都固定取自本次推进的终点
        snapshot = scheduler.advance_with_snapshot(ticks=req.ticks)
    except SchedulerError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"clock": snapshot["clock"], "snapshot": snapshot}


@app.post("/jobs/{job_id}/extend", summary="在跑作业申请延长时限")
def extend_job(job_id: int, req: ExtendRequest):
    try:
        decision, snapshot = scheduler.extend_with_snapshot(
            job_id=job_id, extra=req.extra
        )
    except SchedulerError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"extension_decision": decision, "snapshot": snapshot}


@app.get("/state", summary="查看时钟、预约、节点占用与各作业时间线")
def get_state():
    return scheduler.snapshot()


@app.get("/jobs", summary="列出全部作业")
def list_jobs():
    return {"jobs": [j.to_dict() for j in scheduler.snapshot()["jobs"]]}


@app.get("/jobs/{job_id}", summary="查询单个作业")
def get_job(job_id: int):
    snap = scheduler.snapshot()
    for job in snap["jobs"]:
        if job["id"] == job_id:
            return job
    raise HTTPException(status_code=404, detail=f"作业 {job_id} 不存在")


@app.post("/reset", summary="重置演练（清空作业并把时钟归零）")
def reset():
    scheduler.reset()
    return scheduler.snapshot()


@app.get("/", include_in_schema=False)
def root():
    return {
        "service": app.title,
        "docs": "/docs",
        "nodes": scheduler.nodes,
    }
