"""调度器自测：保守回填、队首预约不推迟、延长冲突、同机约束、节点切换。

直接运行：
    python -m pytest app/test_scheduler.py -v
或通过 ASGI（httpx + FastAPI TestClient）走完整 HTTP 路径。
"""

from __future__ import annotations

import pytest

from app.scheduler import JobStatus, Scheduler, SchedulerError


def make_scheduler() -> Scheduler:
    return Scheduler({"node-a": 2, "node-b": 2})


def place(s: Scheduler, gpus: int, duration: int, node: str):
    """测试辅助：把一个作业直接放到指定节点并立即开跑（用于构造跨节点场景）。"""
    job = s.submit(gpus, duration)
    if job.node != node:  # 正常调度放到了别的节点：手工迁移
        s.allocations[job.node] = [
            item for item in s.allocations[job.node] if item[3] != job.id
        ]
        job.node = node
        job.actual_start = s.clock
        job.actual_end = s.clock + duration
        s.allocations[node].append(
            (job.actual_start, job.actual_end, gpus, job.id)
        )
    return job


# --------------------------------------------------------------------------- #
# 一、纯调度逻辑
# --------------------------------------------------------------------------- #
def test_submit_and_run_immediately():
    s = make_scheduler()
    j1 = s.submit(2, 5)
    assert j1.status is JobStatus.RUNNING
    assert j1.actual_start == 0 and j1.actual_end == 5
    snap = s.snapshot()
    assert snap["nodes"][j1.node]["used_at_clock"] == 2
    assert snap["head_reservation"] is None  # 队列已空


def test_head_reservation_when_blocked():
    """队首要 2 卡、两节点各剩 1 卡时，必须等到某作业释放，公布最早时刻。"""
    s = make_scheduler()
    place(s, 1, 5, "node-a")  # j1 node-a 1 卡 (0,5)
    place(s, 1, 5, "node-b")  # j2 node-b 1 卡 (0,5)
    head = s.submit(2, 3)     # j3 队首，无整节点可用
    assert head.status is JobStatus.QUEUED
    res = s.snapshot()["head_reservation"]
    assert res["job_id"] == head.id
    assert res["earliest_start"] == 5  # t=5 两节点同时空出
    assert set(res["node_candidates"]) == {"node-a", "node-b"}


def test_backfill_does_not_delay_head():
    """经典保守回填：队首等 2 卡，1 卡短作业可回填到空闲卡提前跑，
    且队首预约时刻保持不变。"""
    s = make_scheduler()
    place(s, 1, 10, "node-a")  # j1 占 node-a 1 卡 (0,10)
    place(s, 1, 10, "node-b")  # j2 占 node-b 1 卡 (0,10)
    head = s.submit(2, 4)      # j3 队首，预约 t=10
    assert s.snapshot()["head_reservation"]["earliest_start"] == 10

    backfill = s.submit(1, 3)  # j4：可回填，3 刻度后释放，不影响 t=10
    assert backfill.status is JobStatus.RUNNING
    assert backfill.actual_start == 0
    assert backfill.actual_end == 3
    # 队首预约不得推迟
    assert s.snapshot()["head_reservation"]["earliest_start"] == 10


def test_backfill_blocked_when_it_would_delay_head():
    """回填作业若会导致队首预约失效，则不得提前开跑。

    几何条件：唯一的空卡在“预约时刻唯一能整节点释放”的节点上。
    - node-a：1 卡作业到 6，剩 1 张空卡（候选回填位）
    - node-b：整节点占到 10
    - 队首 2 卡预约 t=6（node-a 释放后是唯一可行节点）
    - 1 卡长作业若回填 node-a 空卡并跨到 t=20，则 t=6 两节点都给不出 2 卡
      （node-b 要到 10），预约被推迟 -> 必须拒绝回填
    """
    s = make_scheduler()
    place(s, 1, 6, "node-a")   # j1 node-a 1 卡 (0,6)，留 1 空卡
    place(s, 2, 10, "node-b")  # j2 node-b 整节点 (0,10)
    head = s.submit(2, 2)      # j3 预约 t=6，唯一候选 node-a
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6
    assert s.snapshot()["head_reservation"]["node_candidates"] == ["node-a"]

    too_long = s.submit(1, 20)  # j4：唯一空卡在 node-a，吃下会毁掉预约
    assert too_long.status is JobStatus.QUEUED
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6
    # j4 的投影最早开始不早于队首开跑时刻
    proj = {j["id"]: j for j in s.snapshot()["jobs"]}[too_long.id]
    assert proj["projected_earliest_start"] >= 6


def test_backfill_accepted_on_other_node_when_head_safe():
    """对照：空卡位于不影响队首预约的节点上时，回填应成功（节点可换的价值）。"""
    s = make_scheduler()
    place(s, 2, 10, "node-a")  # j1 node-a 整节点 (0,10)
    place(s, 1, 6, "node-b")   # j2 node-b 1 卡 (0,6)，留 1 空卡
    head = s.submit(2, 2)      # j3 预约 t=6，候选 node-b
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6

    # 短作业回填 node-b 空卡，t=6 前结束，不影响预约
    short = s.submit(1, 3)
    assert short.status is JobStatus.RUNNING
    assert short.node == "node-b"
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6


def test_head_starts_on_tick_and_frees_backfill():
    """时钟推进：完工清理 -> 队首按预约开跑 -> 被挡住的后续作业在新空位回填。"""
    s = make_scheduler()
    place(s, 1, 5, "node-a")   # j1 node-a 1 卡 (0,5)，留 1 空卡
    place(s, 2, 10, "node-b")  # j2 node-b 整节点 (0,10)
    head = s.submit(2, 2)      # j3 预约 t=5，唯一候选 node-a
    # j4 长 8：回填 node-a 唯一空卡会跨到 t=8，毁掉 t=5 的预约 -> 拒绝
    blocked = s.submit(1, 8)
    assert blocked.status is JobStatus.QUEUED

    s.advance(5)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[1]["status"] == "COMPLETED"
    assert jobs[head.id]["status"] == "RUNNING"
    assert jobs[head.id]["actual_start"] == 5
    assert jobs[head.id]["actual_end"] == 7
    assert jobs[head.id]["node"] == "node-a"
    # head 与 j4 都要在 node-a：head 占 2 卡，j4 暂时仍排不上，保持 QUEUED
    assert jobs[blocked.id]["status"] == "QUEUED"

    # 推进到 t=7：head 完工释放 node-a，j4 立即在 node-a 开跑
    s.advance(2)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[head.id]["status"] == "COMPLETED"
    assert jobs[blocked.id]["status"] == "RUNNING"
    assert jobs[blocked.id]["actual_start"] == 7
    assert jobs[blocked.id]["actual_end"] == 15
    assert jobs[blocked.id]["node"] == "node-a"


def test_same_node_constraint_enforced():
    """2 卡作业绝不允许被拆到两个节点各 1 卡。"""
    s = make_scheduler()
    place(s, 1, 10, "node-a")  # node-a 剩 1 卡
    place(s, 1, 10, "node-b")  # node-b 剩 1 卡
    big = s.submit(2, 1)       # 两节点都只剩 1 卡 -> 排队
    assert big.status is JobStatus.QUEUED
    assert s.snapshot()["head_reservation"]["earliest_start"] == 10
    s.advance(10)
    j = {j["id"]: j for j in s.snapshot()["jobs"]}[big.id]
    assert j["status"] == "RUNNING"
    # 两张卡都在同一个节点
    node = j["node"]
    assert s.snapshot()["nodes"][node]["used_at_clock"] == 2


def test_node_can_swap_for_reservation():
    """预约只锁定时刻不锁定节点：释放哪个节点，队首就上哪个。"""
    s = make_scheduler()
    s.submit(2, 4)  # j1 node-a (0,4)，node-b 空闲
    head = s.submit(2, 2)  # j2 预约 t=4，候选 node-a；node-b 其实现在就能跑 -> 立即开跑
    assert head.status is JobStatus.RUNNING  # node-b 立即可用
    assert head.node == "node-b"

    # 另一场景：两节点都被占，释放节点不同，队首跟随释放节点
    s2 = make_scheduler()
    s2.submit(2, 6)  # j1 node-a (0,6)
    s2.submit(2, 3)  # j2 node-b (0,3)
    h2 = s2.submit(2, 1)  # j3 队首：最早 t=3，在 node-b
    res = s2.snapshot()["head_reservation"]
    assert res["earliest_start"] == 3
    assert res["node_candidates"] == ["node-b"]
    s2.advance(3)
    j3 = {j["id"]: j for j in s2.snapshot()["jobs"]}[h2.id]
    assert j3["status"] == "RUNNING"
    assert j3["node"] == "node-b"
    assert j3["actual_start"] == 3


def test_extension_approved_when_no_waiting_queue():
    s = make_scheduler()
    j = s.submit(1, 5)
    decision = s.extend(j.id, 3)
    assert decision["approved"] is True
    assert decision["end_after"] == 8
    assert s.snapshot()["jobs"][0]["actual_end"] == 8


def test_extension_rejected_when_it_delays_head():
    """延时冲突：在跑作业延长会推迟队首预约 -> 拒绝，沿用原结束时刻。"""
    s = make_scheduler()
    runner = place(s, 2, 5, "node-a")  # j1 占满 node-a (0,5)
    place(s, 2, 5, "node-b")           # j2 占满 node-b (0,5)
    head = s.submit(2, 2)              # j3 队首，预约 t=5（任一节点释放）
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5

    # j1 延长 10 -> node-a 直到 15；node-b 仍在 t=5 释放，队首还能上 node-b，
    # 所以单独延长 j1 其实可批准。要触发拒绝：把 node-b 上的作业也延长。
    ok = s.extend(runner.id, 10)
    assert ok["approved"] is True  # 节点可换：队首改走 node-b，预约 t=5 不变
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5

    # 再延长 node-b 上的 j2：两节点都到 15/15，t=5 没有任何整节点 -> 必须拒绝
    decision = s.extend(2, 10)
    assert decision["approved"] is False
    assert decision["end_after"] == 5
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[2]["actual_end"] == 5          # j2 沿用原结束时刻
    assert jobs[runner.id]["actual_end"] == 15  # j1 的已批准延长保留
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5
    assert jobs[head.id]["status"] == "QUEUED"
    # 拒绝记录留痕
    assert jobs[2]["extension_log"][-1]["approved"] is False


def test_extension_approved_when_head_not_delayed():
    """延长不影响队首预约（另一节点仍能按时开跑）-> 批准，节点可换。"""
    s = make_scheduler()
    runner = place(s, 1, 5, "node-a")  # j1 node-a 1 卡 (0,5)
    place(s, 1, 5, "node-b")           # j2 node-b 1 卡 (0,5)
    head = s.submit(2, 2)              # j3 队首，预约 t=5
    # runner 延长 2 -> node-a 到 7；但 node-b 的 j2 仍在 t=5 释放，
    # 队首 t=5 可在 node-b 开跑，预约不被推迟 -> 批准
    decision = s.extend(runner.id, 2)
    assert decision["approved"] is True
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5
    s.advance(5)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[head.id]["status"] == "RUNNING"
    assert jobs[head.id]["node"] == "node-b"
    assert jobs[runner.id]["actual_end"] == 7


def test_extension_on_non_running_rejected():
    s = make_scheduler()
    place(s, 2, 5, "node-a")  # 占满 node-a
    place(s, 2, 5, "node-b")  # 占满 node-b
    queued = s.submit(2, 1)   # 无整节点 -> 排队
    assert queued.status is JobStatus.QUEUED
    with pytest.raises(SchedulerError):
        s.extend(queued.id, 1)
    with pytest.raises(SchedulerError):
        s.extend(999, 1)


def test_oversized_job_rejected():
    s = make_scheduler()
    with pytest.raises(SchedulerError):
        s.submit(3, 1)
    with pytest.raises(SchedulerError):
        s.submit(1, 0)


def test_reservation_snapshot_matches_internal_state():
    """snapshot 公布的队首预约必须与内部 head_reservation 一致，且永不回退。"""
    s = make_scheduler()
    place(s, 1, 6, "node-a")
    place(s, 2, 10, "node-b")
    head = s.submit(2, 2)
    published = s.snapshot()["head_reservation"]["earliest_start"]
    assert published == s.head_reservation["start"] == 6
    # 回填尝试（无论成功与否）都不能让公布时刻变大
    s.submit(1, 3)    # 可回填
    s.submit(1, 50)   # 会被拒绝
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6
    assert s.head_reservation["start"] == 6
    assert s.head_reservation["job_id"] == head.id
    # 推进到预约时刻前一刻，预约仍为 6；推进到 6 时队首开跑，
    # 被挡的长作业成为新队首并获得自己的预约
    s.advance(5)
    assert s.snapshot()["head_reservation"]["earliest_start"] == 6
    s.advance(1)
    jobs = {j["id"]: j for j in s.snapshot()["jobs"]}
    assert jobs[head.id]["status"] == "RUNNING"
    assert jobs[head.id]["actual_start"] == 6
    new_res = s.snapshot()["head_reservation"]
    assert new_res is not None and new_res["job_id"] != head.id


def test_full_timeline_completes():
    """端到端：所有作业最终 COMPLETED，时间线自洽。"""
    s = make_scheduler()
    place(s, 1, 4, "node-a")  # j1
    place(s, 1, 4, "node-b")  # j2
    j3 = s.submit(2, 3)       # 预约 t=4
    j4 = s.submit(1, 2)       # 可回填（2<4，不推迟 t=4 的预约）
    assert j3.status is JobStatus.QUEUED
    assert j4.status is JobStatus.RUNNING
    s.advance(4)
    s.advance(10)
    snap = s.snapshot()
    assert all(j["status"] == "COMPLETED" for j in snap["jobs"])
    assert snap["head_reservation"] is None
    for j in snap["jobs"]:
        assert j["actual_end"] - j["actual_start"] == j["duration"]
        assert j["node"] in s.nodes
    # 节点上无残留占用
    assert all(v["used_at_clock"] == 0 for v in snap["nodes"].values())


# --------------------------------------------------------------------------- #
# 三、跨预约推进 / 同刻放卡 / 推进原子性与并发
# --------------------------------------------------------------------------- #
def test_advance_jumps_straight_to_reservation_start():
    """一次拨过预约开跑点：作业在预约时刻 t=10 开跑，而不是拖到推进终点。"""
    s = make_scheduler()
    place(s, 1, 10, "node-a")   # j1 node-a 1 卡 (0,10)
    place(s, 2, 10, "node-b")   # j2 node-b 整节点 (0,10)
    head = s.submit(2, 2)       # j3 队首，预约 t=10
    assert head.status is JobStatus.QUEUED
    assert s.snapshot()["head_reservation"]["earliest_start"] == 10

    # 一口气推进 18：越过 t=10 的预约开跑点
    snap = s.advance_with_snapshot(18)
    jobs = {j["id"]: j for j in snap["jobs"]}
    assert snap["clock"] == 18
    assert jobs[head.id]["status"] == "COMPLETED"
    assert jobs[head.id]["actual_start"] == 10
    assert jobs[head.id]["actual_end"] == 12
    # 两节点同在 t=10 放卡，节点任选其一（同机、整 2 卡）
    node = jobs[head.id]["node"]
    assert node in s.nodes
    assert snap["nodes"][node]["capacity"] == 2


def test_advance_starts_and_frees_jobs_within_one_jump():
    """本次推进中开跑的作业，到结束时刻也按时放卡，并启动下一队首。"""
    s = make_scheduler()
    place(s, 2, 10, "node-a")   # j1 node-a 整节点 (0,10)
    j2 = s.submit(2, 2)         # 立即 node-b (0,2)
    j3 = s.submit(2, 3)         # 队首：等 node-a / node-b
    j4 = s.submit(2, 1)         # 继续排队

    snap = s.advance_with_snapshot(30)
    jobs = {j["id"]: j for j in snap["jobs"]}
    assert jobs[j1_id := 1]["status"] == "COMPLETED"
    # j2 在 t=2 完工放卡 -> j3 在 t=2 开跑 -> t=5 完工 -> j4 在 t=5 开跑
    assert (jobs[j2.id]["actual_start"], jobs[j2.id]["actual_end"]) == (0, 2)
    assert (jobs[j3.id]["actual_start"], jobs[j3.id]["actual_end"]) == (2, 5)
    assert (jobs[j4.id]["actual_start"], jobs[j4.id]["actual_end"]) == (5, 6)
    assert jobs[j2.id]["node"] == jobs[j3.id]["node"] == jobs[j4.id]["node"] == "node-b"
    assert all(j["status"] == "COMPLETED" for j in snap["jobs"])
    assert snap["head_reservation"] is None
    for view in snap["nodes"].values():
        assert view["running"] == []


def test_same_tick_completions_free_cards_together():
    """同一时刻完工的作业一起放卡，之后能开跑的作业在同刻依次启动。"""
    s = make_scheduler()
    place(s, 1, 5, "node-a")    # j1 node-a 1 卡 (0,5)
    place(s, 1, 5, "node-a")    # j2 node-a 另 1 卡 (0,5)
    place(s, 2, 5, "node-b")    # 整节点 (0,5)
    j3 = s.submit(2, 2)         # 队首：需 node-a 上两张卡同刻释放才有整节点
    j4 = s.submit(1, 20)        # 后续长作业：现在两节点都满，只能排队
    assert j3.status is JobStatus.QUEUED and j4.status is JobStatus.QUEUED
    assert s.snapshot()["head_reservation"]["earliest_start"] == 5

    snap = s.advance_with_snapshot(5)
    jobs = {j["id"]: j for j in snap["jobs"]}
    assert snap["clock"] == 5
    # t=5 三个作业的卡一起释放；队首 j3 先开跑，j4 随后在另一节点开跑
    assert all(jobs[i]["status"] == "COMPLETED" for i in (1, 2, 3))
    assert jobs[j3.id]["actual_start"] == 5
    assert jobs[j3.id]["actual_end"] == 7
    assert jobs[j4.id]["actual_start"] == 5
    assert jobs[j4.id]["actual_end"] == 25
    # 同一作业不跨节点，且两节点各自占卡数不超过容量
    assert jobs[j3.id]["node"] != jobs[j4.id]["node"]
    for node, view in snap["nodes"].items():
        assert view["used_at_clock"] <= view["capacity"]
        assert all(r["gpus"] <= view["capacity"] for r in view["running"])


def _timeline(snap):
    return {
        j["id"]: (
            j["status"],
            j["node"],
            j["actual_start"],
            j["actual_end"],
        )
        for j in snap["jobs"]
    }


def _allocations(snap):
    return {
        node: [(r["job_id"], r["start"], r["end"], r["gpus"]) for r in v["running"]]
        for node, v in snap["nodes"].items()
    }


def test_path_independence_one_jump_vs_many_steps():
    """无其他写操作时，分几步拨到同一时刻与一次拨到，实际起止/节点/占卡一致。"""
    def build() -> Scheduler:
        s = make_scheduler()
        place(s, 1, 3, "node-a")
        place(s, 2, 7, "node-b")
        s.submit(2, 2)
        s.submit(1, 1)
        s.submit(2, 4)
        s.submit(1, 6)
        s.submit(2, 1)
        return s

    single = build()
    single_snap = single.advance_with_snapshot(12)

    stepped = build()
    for step in (2, 3, 1, 4, 2):  # 共 12
        stepped.advance(step)
    one_by_one = build()
    for _ in range(12):
        one_by_one.advance(1)

    assert single.clock == stepped.clock == one_by_one.clock == 12
    assert _timeline(single_snap) == _timeline(stepped.snapshot())
    assert _timeline(single_snap) == _timeline(one_by_one.snapshot())
    assert _allocations(single_snap) == _allocations(stepped.snapshot())
    assert _allocations(single_snap) == _allocations(one_by_one.snapshot())


def test_long_gap_does_not_scan_ticks():
    """长空档只按完工事件推进，不随刻度数线性扫描。"""
    import time

    s = make_scheduler()
    place(s, 1, 5, "node-a")
    big = 10**9
    t0 = time.monotonic()
    snap = s.advance_with_snapshot(big)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"推进 {big} 刻度耗时 {elapsed:.3f}s，疑似逐刻扫描"
    assert snap["clock"] == big
    assert snap["jobs"][0]["status"] == "COMPLETED"


def test_snapshot_readable_while_advance_in_progress():
    """推进期间 GET /state 不等待推进结束，可读到最近一次完整状态。"""
    import threading

    s = make_scheduler()
    place(s, 1, 10, "node-a")
    place(s, 2, 10, "node-b")
    s.submit(2, 5)

    original_publish = s._publish_current
    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def blocking_publish():
        calls["n"] += 1
        snap = original_publish()
        if calls["n"] == 1:  # t=10 事件已发布，阻塞在继续推进（终点 100）之前
            entered.set()
            release.wait(timeout=5)
        return snap

    s._publish_current = blocking_publish  # type: ignore[method-assign]

    result = {}

    def run_advance():
        result["snap"] = s.advance_with_snapshot(100)

    advancer = threading.Thread(target=run_advance)
    advancer.start()
    try:
        assert entered.wait(timeout=5), "推进未按预期在中间事件处停顿"
        # 推进仍持有写锁；读取必须立即返回已发布快照
        import time

        t0 = time.monotonic()
        mid = s.snapshot()
        assert time.monotonic() - t0 < 0.5
        assert mid["clock"] == 10
        assert mid["jobs"][0]["status"] == "COMPLETED"  # 已公布中间状态的完工
        # 中间快照自身完整：时钟、作业、占用都自洽
        for view in mid["nodes"].values():
            for r in view["running"]:
                assert r["end"] > mid["clock"]
    finally:
        release.set()
        advancer.join(timeout=5)
    assert not advancer.is_alive()
    assert result["snap"]["clock"] == 100


def test_other_writes_serialize_around_advance():
    """其他写操作要么整次在推进之前、要么整次在之后；推进回包取终点。"""
    import threading

    s = make_scheduler()
    place(s, 1, 10, "node-a")
    place(s, 2, 10, "node-b")
    s.submit(2, 5)

    original_publish = s._publish_current
    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def blocking_publish():
        calls["n"] += 1
        snap = original_publish()
        if calls["n"] == 1:  # t=10 事件已发布，阻塞在继续推进（终点 100）之前
            entered.set()
            release.wait(timeout=5)
        return snap

    s._publish_current = blocking_publish  # type: ignore[method-assign]

    advance_result = {}
    submit_result = {}

    def run_advance():
        advance_result["snap"] = s.advance_with_snapshot(100)

    def run_submit():
        submit_result["job"], submit_result["snap"] = s.submit_with_snapshot(1, 2)

    advancer = threading.Thread(target=run_advance)
    advancer.start()
    try:
        assert entered.wait(timeout=5)
        submitter = threading.Thread(target=run_submit)
        submitter.start()
        submitter.join(timeout=0.5)
        assert submitter.is_alive(), "推进期间提交必须在写锁外等待"
    finally:
        release.set()
        advancer.join(timeout=5)
    submitter.join(timeout=5)
    assert not submitter.is_alive()

    assert advance_result["snap"]["clock"] == 100
    assert submit_result["job"].submit_time == 100  # 整次推进之后生效
    assert submit_result["snap"]["clock"] == 100
    # 推进回包快照取自终点，且不包含在其之后才提交的作业
    assert {j["id"] for j in advance_result["snap"]["jobs"]} == {1, 2, 3}
    assert {j["id"] for j in submit_result["snap"]["jobs"]} == {1, 2, 3, 4}


def test_api_advance_over_reservation_returns_endpoint_snapshot(client):
    from app.main import scheduler

    place(scheduler, 1, 10, "node-a")
    place(scheduler, 2, 10, "node-b")
    r = client.post("/jobs", json={"gpus": 2, "duration": 3})
    head_id = r.json()["submitted"]["id"]

    r = client.post("/clock/advance", json={"ticks": 15})
    body = r.json()
    assert body["clock"] == 15
    assert body["snapshot"]["clock"] == 15
    head = next(j for j in body["snapshot"]["jobs"] if j["id"] == head_id)
    assert head["actual_start"] == 10  # 预约开跑点，而非终点 15
    assert head["actual_end"] == 13


# --------------------------------------------------------------------------- #
# 四、FastAPI HTTP 路径
# --------------------------------------------------------------------------- #
@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import app, scheduler

    scheduler.reset()
    with TestClient(app) as c:
        yield c


def test_api_backfill_and_reservation_flow(client):
    from app.main import scheduler

    # node-a：1 卡作业到 10（留 1 空卡）；node-b：整节点占到 10
    j1 = scheduler.submit(1, 10)
    if j1.node != "node-a":  # 强制落到 node-a
        scheduler.allocations[j1.node] = [
            it for it in scheduler.allocations[j1.node] if it[3] != j1.id
        ]
        j1.node = "node-a"
        scheduler.allocations["node-a"].append((0, 10, 1, j1.id))
    j2 = scheduler.submit(2, 10)  # node-b 整节点
    assert j2.node == "node-b"

    # 队首 2 卡作业：预约 t=10（两节点同时释放）
    r = client.post("/jobs", json={"gpus": 2, "duration": 4})
    head_id = r.json()["submitted"]["id"]
    assert r.json()["snapshot"]["head_reservation"]["earliest_start"] == 10
    # 短作业（3 < 10）可回填 node-a 空卡，不影响预约
    r = client.post("/jobs", json={"gpus": 1, "duration": 3})
    assert r.json()["submitted"]["status"] == "RUNNING"
    # 长作业（20 跨 t=10）回填会让 node-a 在 t=10 给不出 2 卡；
    # 但 node-b 同时释放，队首仍可上 node-b —— 故这里再占掉 node-b 的释放：
    # 改为断言“预约不被推迟”，并构造一个真正被挡的回填：
    r = client.post("/jobs", json={"gpus": 1, "duration": 20})
    # node-a 空卡已被短作业占到 t=3，t=3 后该卡空出；长作业从 t=0 视角放不下，
    # 只能排队（保守回填只允许“现在”开跑）
    assert r.json()["submitted"]["status"] == "QUEUED"
    assert client.get("/state").json()["head_reservation"]["earliest_start"] == 10

    # 推进到 t=10，队首开跑
    snap = client.post("/clock/advance", json={"ticks": 10}).json()["snapshot"]
    head = next(j for j in snap["jobs"] if j["id"] == head_id)
    assert head["status"] == "RUNNING"
    assert head["actual_start"] == 10
    assert snap["clock"] == 10

    # 非法请求
    assert client.post("/jobs", json={"gpus": 3, "duration": 1}).status_code == 422
    assert client.post("/clock/advance", json={"ticks": 0}).status_code == 422


def test_api_extension_conflict(client):
    from app.main import scheduler

    # 两节点各被一个 2 卡作业占满，都在 t=5 释放；队首（2 卡）预约 t=5
    runner_resp = client.post("/jobs", json={"gpus": 2, "duration": 5}).json()["submitted"]
    other = scheduler.submit(2, 5)
    target = "node-b" if runner_resp["node"] == "node-a" else "node-a"
    if other.node != target:
        scheduler.allocations[other.node] = [
            it for it in scheduler.allocations[other.node] if it[3] != other.id
        ]
        other.node = target
        scheduler.allocations[target].append((0, 5, 2, other.id))

    head = client.post("/jobs", json={"gpus": 2, "duration": 2}).json()["submitted"]
    assert client.get("/state").json()["head_reservation"]["earliest_start"] == 5

    # 延长第一个作业：另一节点仍按时释放，节点可换 -> 批准
    r = client.post(f"/jobs/{runner_resp['id']}/extend", json={"extra": 10})
    assert r.json()["extension_decision"]["approved"] is True
    assert client.get("/state").json()["head_reservation"]["earliest_start"] == 5

    # 再延长另一节点上的作业：两节点都无法在 t=5 提供 2 卡 -> 拒绝
    r = client.post(f"/jobs/{other.id}/extend", json={"extra": 10})
    assert r.json()["extension_decision"]["approved"] is False
    assert r.json()["snapshot"]["head_reservation"]["earliest_start"] == 5

    # 推进后队首按原预约 t=5 开跑（在未延长的节点上）
    snap = client.post("/clock/advance", json={"ticks": 5}).json()["snapshot"]
    h = next(j for j in snap["jobs"] if j["id"] == head["id"])
    assert h["actual_start"] == 5
    assert (
        client.get(f"/jobs/{other.id}").json()["extension_log"][0]["approved"]
        is False
    )
    assert client.post("/reset").json()["clock"] == 0
