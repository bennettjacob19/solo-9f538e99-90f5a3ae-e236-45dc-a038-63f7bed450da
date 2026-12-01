"""GPU 批处理队列调度核心（纯逻辑，不依赖 Web 框架）。

模型：
- 每个节点有固定数量的同构 GPU；一个作业申请的所有卡必须落在同一节点。
- 演练时钟为整数时刻（单位可理解为“分钟”），由外部显式推进。
- 节点占用用区间 [start, end) 表示；只有 RUNNING 的作业占用节点。
- 队首（QUEUED 中提交最早的作业）若当前开跑不了，就预约“所有节点上
  可行的最早开跑时刻”，该预约时刻在后续调度中不得被推迟；节点可以换。
- 后续作业允许提前开跑（保守回填），前提是回填后队首仍能在其预约时刻
  （或更早）开跑——通过“模拟占用 + 全节点可行性”检查来保证。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    # 申请延长被拒绝时状态不变，仍为 RUNNING，结束时刻沿用原值


@dataclass
class Job:
    id: int
    gpus: int
    duration: int                      # 申请的占卡时长（时钟单位）
    submit_time: int
    status: JobStatus = JobStatus.QUEUED
    node: Optional[str] = None
    actual_start: Optional[int] = None
    actual_end: Optional[int] = None
    extension_log: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "gpus": self.gpus,
            "duration": self.duration,
            "submit_time": self.submit_time,
            "status": self.status.value,
            "node": self.node,
            "actual_start": self.actual_start,
            "actual_end": self.actual_end,
            "extension_log": list(self.extension_log),
        }


class SchedulerError(Exception):
    """请求参数或状态不合法。"""


def _gpu_load(intervals: List[Tuple[int, int, int]], t: int) -> int:
    """时刻 t 处各区间占用的 GPU 总数。区间为 (start, end, gpus)。"""
    return sum(g for s, e, g in intervals if s <= t < e)


class Scheduler:
    def __init__(self, nodes: Dict[str, int]):
        # nodes: 节点名 -> GPU 数
        if not nodes:
            raise ValueError("至少需要一个节点")
        self.nodes: Dict[str, int] = dict(nodes)
        self.clock: int = 0
        self.jobs: Dict[int, Job] = {}
        self.allocations: Dict[str, List[Tuple[int, int, int, int]]] = {
            n: [] for n in nodes
        }  # 节点 -> [(start, end, gpus, job_id)]，仅 RUNNING 作业
        self._next_id = 1
        self._lock = threading.RLock()
        # 当前队首预约：{"job_id", "start"}。只锁定“时刻”，不锁定节点。
        self.head_reservation: Optional[dict] = None

    # ------------------------------------------------------------------ #
    # 基础工具
    # ------------------------------------------------------------------ #
    def _intervals(self, node: str) -> List[Tuple[int, int, int]]:
        return [(s, e, g) for s, e, g, _ in self.allocations[node]]

    def _feasible_on_node(
        self,
        node: str,
        gpus: int,
        start: int,
        end: int,
        extra: Optional[Tuple[int, int, int]] = None,
    ) -> bool:
        """在节点上放置 [start, end) 占 gpus 张卡（可叠加一个候选区间），
        任意时刻占用是否都不超过节点容量。"""
        cap = self.nodes[node]
        intervals = self._intervals(node)
        if extra is not None:
            intervals = intervals + [extra]
        # 只需在区间端点（以及 start）处检查 GPU 负载
        points = {start, end}
        for s, e, _g in intervals:
            points.add(s)
            points.add(e)
        for t in points:
            if start <= t < end and _gpu_load(intervals, t) + gpus > cap:
                return False
        return True

    def _earliest_start_on_node(
        self,
        node: str,
        gpus: int,
        duration: int,
        not_before: int,
    ) -> Optional[int]:
        """某节点上，从 not_before 起可以完整放下该作业的最早开始时刻；
        放不下（卡数超容量）返回 None。"""
        if gpus > self.nodes[node]:
            return None
        intervals = self._intervals(node)
        candidates = {not_before}
        for s, e, _g in intervals:
            if e >= not_before:
                candidates.add(e)
        for t in sorted(candidates):
            if t < not_before:
                continue
            if self._feasible_on_node(node, gpus, t, t + duration):
                return t
        return None

    def _earliest_start_any_node(
        self, gpus: int, duration: int, not_before: int
    ) -> Optional[Tuple[int, int, str]]:
        """全集群最早可行开跑：返回 (start, end, node)。节点可以换。"""
        best: Optional[Tuple[int, int, str]] = None
        for node in self.nodes:
            t = self._earliest_start_on_node(node, gpus, duration, not_before)
            if t is None:
                continue
            cand = (t, t + duration, node)
            if best is None or t < best[0]:
                best = cand
        return best

    def _head_reservation_holds(
        self, head: Job, reserved_start: int
    ) -> bool:
        """队首预约是否仍成立：当前占用下，至少有一个节点能让队首在
        reserved_start（或更早）开跑。"""
        best = self._earliest_start_any_node(
            head.gpus, head.duration, max(self.clock, head.submit_time)
        )
        if best is None:
            return False
        return best[0] <= reserved_start

    # ------------------------------------------------------------------ #
    # 对外操作
    # ------------------------------------------------------------------ #
    def submit(self, gpus: int, duration: int) -> Job:
        with self._lock:
            if not isinstance(gpus, int) or gpus <= 0:
                raise SchedulerError("gpus 必须为正整数")
            if not isinstance(duration, int) or duration <= 0:
                raise SchedulerError("duration 必须为正整数")
            if gpus > max(self.nodes.values()):
                raise SchedulerError(
                    f"单节点最大 {max(self.nodes.values())} 卡，作业申请 {gpus} 卡无法满足"
                )
            job = Job(
                id=self._next_id,
                gpus=gpus,
                duration=duration,
                submit_time=self.clock,
            )
            self._next_id += 1
            self.jobs[job.id] = job
            self._run_schedule()
            return job

    def advance(self, ticks: int) -> None:
        with self._lock:
            if not isinstance(ticks, int) or ticks <= 0:
                raise SchedulerError("推进量必须为正整数")
            self.clock += ticks
            self._complete_finished()
            self._run_schedule()

    def extend(self, job_id: int, extra: int) -> dict:
        """在跑作业申请延长 extra 个时钟单位。

        约束：延长后队首（若存在等待队列）的预约时刻不得被推迟。
        被拒绝则作业沿用原结束时刻。
        """
        with self._lock:
            if not isinstance(extra, int) or extra <= 0:
                raise SchedulerError("延长量必须为正整数")
            job = self.jobs.get(job_id)
            if job is None:
                raise SchedulerError(f"作业 {job_id} 不存在")
            if job.status is not JobStatus.RUNNING:
                raise SchedulerError(
                    f"作业 {job_id} 状态为 {job.status.value}，只有 RUNNING 作业可申请延长"
                )

            old_end = job.actual_end
            new_end = old_end + extra
            queued = [j for j in self._ordered_jobs() if j.status is JobStatus.QUEUED]
            head = queued[0] if queued else None

            # 以“当前已公布的队首预约时刻”为裁决基准（预约不得推迟）
            reserved_start = (
                self.head_reservation["start"]
                if head is not None and self.head_reservation
                and self.head_reservation["job_id"] == head.id
                else None
            )

            # 模拟延长：替换该作业在节点上的占用区间
            node = job.node
            saved = list(self.allocations[node])
            self.allocations[node] = [
                (s, new_end, g, jid) if jid == job_id else (s, e, g, jid)
                for s, e, g, jid in saved
            ]
            if head is not None:
                if reserved_start is None:
                    # 理论不可达：有排队队首时 _run_schedule 必已写预约
                    approved = False
                else:
                    best = self._earliest_start_any_node(
                        head.gpus, head.duration, max(self.clock, head.submit_time)
                    )
                    approved = best is not None and best[0] <= reserved_start
            else:
                # 没有等待队列：延长只影响未来，不推迟任何既有预约
                approved = True
            if not approved:
                self.allocations[node] = saved

            record = {
                "time": self.clock,
                "extra": extra,
                "approved": approved,
                "end_before": old_end,
                "end_after": new_end if approved else old_end,
            }
            job.extension_log.append(record)
            if approved:
                job.actual_end = new_end
                job.duration = new_end - job.actual_start
            self._run_schedule()
            return record

    # ------------------------------------------------------------------ #
    # 调度主循环
    # ------------------------------------------------------------------ #
    def _ordered_jobs(self) -> List[Job]:
        return [self.jobs[k] for k in sorted(self.jobs, key=lambda i: (self.jobs[i].submit_time, i))]

    def _complete_finished(self) -> None:
        for job in self.jobs.values():
            if job.status is JobStatus.RUNNING and job.actual_end <= self.clock:
                job.status = JobStatus.COMPLETED
                self.allocations[job.node] = [
                    item for item in self.allocations[job.node] if item[3] != job.id
                ]

    def _start_job(self, job: Job, node: str, start: int) -> None:
        end = start + job.duration
        job.status = JobStatus.RUNNING
        job.node = node
        job.actual_start = start
        job.actual_end = end
        # 回填试探时区间可能已登记（同 start/end/gpus），避免重复追加
        already = any(item[3] == job.id for item in self.allocations[node])
        if not already:
            self.allocations[node].append((start, end, job.gpus, job.id))

    def _run_schedule(self) -> None:
        """每个事件（提交 / 时钟推进 / 延长裁决）后调用。

        步骤：
        1. 完工清理；
        2. 队首能现在开跑就立即开跑（节点任选，保持预约不被推迟）；
        3. 否则公布/维持队首最早预约时刻（时刻不得推迟，可提前，节点可换）；
        4. 后续作业逐个尝试在“现在”回填，回填不得使队首预约失效。
        """
        self._complete_finished()
        queued = [j for j in self._ordered_jobs() if j.status is JobStatus.QUEUED]
        if not queued:
            self.head_reservation = None
            return

        head = queued[0]
        now = self.clock

        # 2. 队首能否现在开跑
        immediate = self._earliest_start_any_node(head.gpus, head.duration, now)
        if immediate is not None and immediate[0] == now:
            self._start_job(head, immediate[2], now)
            self.head_reservation = None
            queued = queued[1:]
            if not queued:
                return
            head = queued[0]

        # 3. 队首预约时刻：全节点最早可行值；与既有预约取较早者，绝不推迟
        reservation = self._earliest_start_any_node(
            head.gpus, head.duration, now
        )
        # 卡数超容量的作业在提交时已拒绝，这里 reservation 必非 None
        reserved_start = reservation[0]
        if (
            self.head_reservation is None
            or self.head_reservation["job_id"] != head.id
        ):
            self.head_reservation = {"job_id": head.id, "start": reserved_start}
        else:
            # 同一队首：预约只允许提前，不允许被回填/延长推迟
            self.head_reservation["start"] = min(
                self.head_reservation["start"], reserved_start
            )
            reserved_start = self.head_reservation["start"]

        # 4. 后续作业保守回填：只允许“现在”开跑，且不得推迟队首预约
        for job in queued[1:]:
            placed = False
            for node in sorted(self.nodes):
                if not self._feasible_on_node(node, job.gpus, now, now + job.duration):
                    continue
                # 模拟放上该作业，再验证队首预约仍成立（节点可换）
                self.allocations[node].append(
                    (now, now + job.duration, job.gpus, job.id)
                )
                if self._head_reservation_holds(head, reserved_start):
                    self._start_job(job, node, now)
                    placed = True
                    break
                # 回滚试探
                self.allocations[node].pop()
            if not placed:
                continue  # 留在队列，等后续时钟推进再试

    # ------------------------------------------------------------------ #
    # 状态视图
    # ------------------------------------------------------------------ #
    def _projected_starts(self) -> Dict[int, dict]:
        """为每个 QUEUED 作业估算最早可开跑时刻（基于当前占用的投影，
        不改变真实状态）。"""
        shadow = Scheduler(self.nodes)
        shadow.clock = self.clock
        shadow._next_id = self._next_id
        for jid, job in self.jobs.items():
            clone = Job(
                id=job.id,
                gpus=job.gpus,
                duration=job.duration,
                submit_time=job.submit_time,
                status=job.status,
                node=job.node,
                actual_start=job.actual_start,
                actual_end=job.actual_end,
            )
            shadow.jobs[jid] = clone
            if job.status is JobStatus.RUNNING:
                shadow.allocations[job.node].append(
                    (job.actual_start, job.actual_end, job.gpus, job.id)
                )

        projected: Dict[int, dict] = {}
        for job in self._ordered_jobs():
            if job.status is not JobStatus.QUEUED:
                continue
            best = shadow._earliest_start_any_node(
                job.gpus, job.duration, shadow.clock
            )
            if best is None:
                projected[job.id] = {"start": None, "node": None}
                continue
            start, _end, node = best
            projected[job.id] = {"start": start, "node": node}
            # 把投影占用加进影子调度器，使后续作业的估算考虑前面的排队者
            shadow.allocations[node].append(
                (start, start + job.duration, job.gpus, job.id)
            )
        return projected

    def snapshot(self) -> dict:
        with self._lock:
            self._complete_finished()
            projected = self._projected_starts()
            queued = [j for j in self._ordered_jobs() if j.status is JobStatus.QUEUED]
            head_reservation = None
            if queued:
                head = queued[0]
                p = projected[head.id]
                head_reservation = {
                    "job_id": head.id,
                    "earliest_start": p["start"],
                    "projected_end": (p["start"] + head.duration) if p["start"] is not None else None,
                    "node_candidates": sorted(
                        n
                        for n in self.nodes
                        if (t := self._earliest_start_on_node(
                            n, head.gpus, head.duration, self.clock
                        ))
                        is not None
                        and t == p["start"]
                    ),
                }

            node_views = {}
            for node, cap in self.nodes.items():
                intervals = self._intervals(node)
                used_now = _gpu_load(intervals, self.clock)
                node_views[node] = {
                    "capacity": cap,
                    "used_at_clock": used_now,
                    "free_at_clock": cap - used_now,
                    "running": [
                        {"job_id": jid, "start": s, "end": e, "gpus": g}
                        for s, e, g, jid in sorted(self.allocations[node])
                    ],
                }

            return {
                "clock": self.clock,
                "nodes": node_views,
                "head_reservation": head_reservation,
                "jobs": [
                    {
                        **job.to_dict(),
                        "projected_earliest_start": projected.get(job.id, {}).get("start"),
                        "projected_node": projected.get(job.id, {}).get("node"),
                    }
                    for job in self._ordered_jobs()
                ],
            }

    def reset(self) -> None:
        with self._lock:
            self.clock = 0
            self.jobs.clear()
            for n in self.allocations:
                self.allocations[n].clear()
            self._next_id = 1
            self.head_reservation = None
