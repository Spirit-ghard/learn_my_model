import json
import os
import time
from pathlib import Path
from typing import Dict, List
import av
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from libero.libero import benchmark
from PIL import Image


def decode_shard_frames(mp4_path: str, out_h: int, out_w: int) -> np.ndarray:
    """一次性顺序解码单个 MP4 分片并双线性缩放到 (out_h, out_w)"""
    container = av.open(mp4_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    frames = []
    for frame in container.decode(stream):
        rgb = frame.to_ndarray(format="rgb24")
        im = Image.fromarray(rgb).resize((out_w, out_h), Image.BILINEAR)
        frames.append(np.asarray(im, dtype=np.uint8))
    container.close()
    return np.stack(frames, axis=0)


def main():
    out_dir = Path("./data/libero_spatial_128x128")
    if (out_dir / "meta.json").exists():
        print(f"[LIBERO-Prep] 数据缓存已就绪: {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    img_h, img_w = 128, 128
    t0 = time.time()

    # 1. 通过官方任务语言指令字符串精确建立 dataset task_index -> LIBERO-Spatial suite_tid (0..9) 映射
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    lang_to_suite_tid: Dict[str, int] = {}
    suite_tasks_meta = []
    for tid in range(suite.n_tasks):
        lang = suite.get_task(tid).language
        lang_to_suite_tid[lang] = tid
        suite_tasks_meta.append({"suite_tid": tid, "name": suite.get_task(tid).name, "language": lang})

    tasks_pq = pq.read_table(hf_hub_download("lerobot/libero", "meta/tasks.parquet", repo_type="dataset")).to_pydict()
    ds_tidx_to_suite_tid: Dict[int, int] = {}
    for ds_tidx, lang in zip(tasks_pq["task_index"], tasks_pq["__index_level_0__"]):
        if lang in lang_to_suite_tid:
            ds_tidx_to_suite_tid[int(ds_tidx)] = lang_to_suite_tid[lang]
    assert len(ds_tidx_to_suite_tid) == 10, f"Expected 10 LIBERO-Spatial tasks, got {len(ds_tidx_to_suite_tid)}"
    print(f"[LIBERO-Prep] 10 个 LIBERO-Spatial 任务映射核验通过: {ds_tidx_to_suite_tid}", flush=True)

    # 2. 读取 episodes 元信息，只筛选包含 LIBERO-Spatial 任务的 data 分片与 video 分片
    ep_pq = pq.read_table(
        hf_hub_download("lerobot/libero", "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset")
    ).to_pydict()
    num_all_eps = len(ep_pq["episode_index"])

    # 先找出哪些 data/file-XXX.parquet 含有 task_index in ds_tidx_to_suite_tid
    unique_data_files = sorted(set(ep_pq["data/file_index"]))
    ep_rows_by_ep: Dict[int, Dict[str, np.ndarray]] = {}
    spatial_ep_to_suite_tid: Dict[int, int] = {}

    # LIBERO-Spatial 集中在 task_index 30..39，从后往前扫描或全量轻量下载 parquet (每个仅 ~30KB)
    from huggingface_hub import snapshot_download
    print(f"[LIBERO-Prep] 正在并发拉取 {len(unique_data_files)} 个轻量状态/动作 Parquet 分片...", flush=True)
    snap_root = Path(snapshot_download("lerobot/libero", repo_type="dataset", allow_patterns=["data/**"], max_workers=8))
    for dfi in unique_data_files:
        p = snap_root / f"data/chunk-000/file-{dfi:03d}.parquet"
        tbl = pq.read_table(p)
        tidxs = tbl["task_index"].to_numpy()
        mask = np.isin(tidxs, list(ds_tidx_to_suite_tid.keys()))
        if not mask.any():
            continue
        ep_arr = tbl["episode_index"].to_numpy()
        st_arr = np.stack(tbl["observation.state"].to_pylist()).astype(np.float32)
        ac_arr = np.stack(tbl["action"].to_pylist()).astype(np.float32)
        fr_arr = tbl["frame_index"].to_numpy().astype(np.int32)
        for ei in np.unique(ep_arr[mask]):
            m_e = ep_arr == ei
            ds_t = int(tidxs[m_e][0])
            spatial_ep_to_suite_tid[int(ei)] = ds_tidx_to_suite_tid[ds_t]
            item = ep_rows_by_ep.setdefault(int(ei), {"st": [], "ac": [], "fr": []})
            item["st"].append(st_arr[m_e])
            item["ac"].append(ac_arr[m_e])
            item["fr"].append(fr_arr[m_e])

    spatial_eps = sorted(spatial_ep_to_suite_tid.keys())
    total_frames = sum(int(ep_pq["length"][ei]) for ei in spatial_eps)
    print(f"[LIBERO-Prep] 命中 LIBERO-Spatial 轨迹 {len(spatial_eps)} 条，总帧数 {total_frames}！", flush=True)

    # 3. 分配 128x128 零拷贝 memmap，并按 video shard 顺序仅下载解码所需 MP4（每个分片仅解码 1 次）
    front_mm = np.lib.format.open_memmap(
        out_dir / "front.npy", mode="w+", dtype=np.uint8, shape=(total_frames, img_h, img_w, 3)
    )
    wrist_mm = np.lib.format.open_memmap(
        out_dir / "wrist.npy", mode="w+", dtype=np.uint8, shape=(total_frames, img_h, img_w, 3)
    )
    states_all = np.zeros((total_frames, 8), dtype=np.float32)
    actions_all = np.zeros((total_frames, 7), dtype=np.float32)
    ep_ids_all = np.zeros((total_frames,), dtype=np.int32)
    task_ids_all = np.zeros((total_frames,), dtype=np.int32)

    eps_by_vshard: Dict[int, List[int]] = {}
    for ei in spatial_eps:
        vfi = int(ep_pq["videos/observation.images.image/file_index"][ei])
        eps_by_vshard.setdefault(vfi, []).append(ei)

    cursor = 0
    for idx_s, (vfi, ep_list) in enumerate(sorted(eps_by_vshard.items()), 1):
        p_f = hf_hub_download(
            "lerobot/libero", f"videos/observation.images.image/chunk-000/file-{vfi:03d}.mp4", repo_type="dataset"
        )
        p_w = hf_hub_download(
            "lerobot/libero", f"videos/observation.images.image2/chunk-000/file-{vfi:03d}.mp4", repo_type="dataset"
        )
        print(f"  -> [{idx_s}/{len(eps_by_vshard)}] 解码视频分片 file-{vfi:03d}.mp4 ({len(ep_list)} 条轨迹)...", flush=True)
        shard_f = decode_shard_frames(p_f, img_h, img_w)
        shard_w = decode_shard_frames(p_w, img_h, img_w)

        for ei in ep_list:
            length = int(ep_pq["length"][ei])
            st_f = int(round(float(ep_pq["videos/observation.images.image/from_timestamp"][ei]) * 10.0))
            st_w = int(round(float(ep_pq["videos/observation.images.image2/from_timestamp"][ei]) * 10.0))

            row_pack = ep_rows_by_ep[ei]
            st_cat = np.concatenate(row_pack["st"], axis=0)
            ac_cat = np.concatenate(row_pack["ac"], axis=0)
            fr_cat = np.concatenate(row_pack["fr"], axis=0)
            order = np.argsort(fr_cat)
            st_cat, ac_cat = st_cat[order], ac_cat[order]
            assert len(st_cat) == length, f"ep {ei}: len(st)={len(st_cat)} != {length}"

            front_mm[cursor : cursor + length] = shard_f[st_f : st_f + length]
            wrist_mm[cursor : cursor + length] = shard_w[st_w : st_w + length]
            states_all[cursor : cursor + length] = st_cat
            actions_all[cursor : cursor + length] = ac_cat
            ep_ids_all[cursor : cursor + length] = ei
            task_ids_all[cursor : cursor + length] = spatial_ep_to_suite_tid[ei]
            cursor += length

        front_mm.flush()
        wrist_mm.flush()

    assert cursor == total_frames
    del front_mm, wrist_mm
    np.save(out_dir / "states.npy", states_all)
    np.save(out_dir / "actions.npy", actions_all)
    np.save(out_dir / "ep_ids.npy", ep_ids_all)
    np.save(out_dir / "task_ids.npy", task_ids_all)

    task_counts = {int(t): int((task_ids_all == t).sum()) for t in range(10)}
    meta = {
        "suite": "libero_spatial",
        "num_tasks": 10,
        "num_episodes": len(spatial_eps),
        "num_frames": int(total_frames),
        "img_h": img_h,
        "img_w": img_w,
        "task_frame_counts": task_counts,
        "tasks": suite_tasks_meta,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[LIBERO-Prep Done] 耗时 {time.time()-t0:.1f}s | {len(spatial_eps)} 条轨迹 / {total_frames} 帧 (128x128) 已就绪: {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
