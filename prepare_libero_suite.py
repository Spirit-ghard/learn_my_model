import argparse
import json
import time
from pathlib import Path
from typing import Dict, List
import av
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from libero.libero import benchmark
from PIL import Image

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def decode_shard_frames(mp4_path: str, out_h: int, out_w: int) -> np.ndarray:
    """顺序解码单个 MP4 分片并双线性缩放到 (out_h, out_w)"""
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
    parser = argparse.ArgumentParser(description="按官方语言指令精确对齐准备任意 LIBERO 10 任务套件缓存")
    parser.add_argument("--suite", type=str, required=True, choices=SUITES)
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--img-size", type=int, default=128)
    args = parser.parse_args()

    img_h = img_w = args.img_size
    out_dir = Path(args.out_dir or f"./data/{args.suite}_{img_h}x{img_w}")
    if (out_dir / "meta.json").exists():
        print(f"[LIBERO-Prep] {args.suite} 缓存已存在: {out_dir}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    suite = benchmark.get_benchmark_dict()[args.suite]()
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
    assert len(ds_tidx_to_suite_tid) == 10, f"{args.suite}: expected 10 matched tasks, got {len(ds_tidx_to_suite_tid)}"
    print(f"[LIBERO-Prep] {args.suite} 10 任务语言映射通过: {ds_tidx_to_suite_tid}", flush=True)

    ep_pq = pq.read_table(
        hf_hub_download("lerobot/libero", "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset")
    ).to_pydict()
    unique_data_files = sorted(set(ep_pq["data/file_index"]))
    ep_rows_by_ep: Dict[int, Dict[str, list]] = {}
    suite_ep_to_tid: Dict[int, int] = {}

    snap_root = Path(snapshot_download("lerobot/libero", repo_type="dataset", allow_patterns=["data/**"], max_workers=8))
    target_tidxs = list(ds_tidx_to_suite_tid.keys())
    for dfi in unique_data_files:
        tbl = pq.read_table(snap_root / f"data/chunk-000/file-{dfi:03d}.parquet")
        tidxs = tbl["task_index"].to_numpy()
        mask = np.isin(tidxs, target_tidxs)
        if not mask.any():
            continue
        ep_arr = tbl["episode_index"].to_numpy()
        st_arr = np.stack(tbl["observation.state"].to_pylist()).astype(np.float32)
        ac_arr = np.stack(tbl["action"].to_pylist()).astype(np.float32)
        fr_arr = tbl["frame_index"].to_numpy().astype(np.int32)
        for ei in np.unique(ep_arr[mask]):
            m_e = ep_arr == ei
            ds_t = int(tidxs[m_e][0])
            suite_ep_to_tid[int(ei)] = ds_tidx_to_suite_tid[ds_t]
            item = ep_rows_by_ep.setdefault(int(ei), {"st": [], "ac": [], "fr": []})
            item["st"].append(st_arr[m_e])
            item["ac"].append(ac_arr[m_e])
            item["fr"].append(fr_arr[m_e])

    suite_eps = sorted(suite_ep_to_tid.keys())
    total_frames = sum(int(ep_pq["length"][ei]) for ei in suite_eps)
    print(f"[LIBERO-Prep] {args.suite}: 命中 {len(suite_eps)} 条轨迹, 总帧数 {total_frames}", flush=True)

    front_mm = np.lib.format.open_memmap(out_dir / "front.npy", mode="w+", dtype=np.uint8, shape=(total_frames, img_h, img_w, 3))
    wrist_mm = np.lib.format.open_memmap(out_dir / "wrist.npy", mode="w+", dtype=np.uint8, shape=(total_frames, img_h, img_w, 3))
    states_all = np.zeros((total_frames, 8), dtype=np.float32)
    actions_all = np.zeros((total_frames, 7), dtype=np.float32)
    ep_ids_all = np.zeros((total_frames,), dtype=np.int32)
    task_ids_all = np.zeros((total_frames,), dtype=np.int32)

    eps_by_vshard: Dict[int, List[int]] = {}
    for ei in suite_eps:
        vfi = int(ep_pq["videos/observation.images.image/file_index"][ei])
        eps_by_vshard.setdefault(vfi, []).append(ei)

    cursor = 0
    for idx_s, (vfi, ep_list) in enumerate(sorted(eps_by_vshard.items()), 1):
        p_f = hf_hub_download("lerobot/libero", f"videos/observation.images.image/chunk-000/file-{vfi:03d}.mp4", repo_type="dataset")
        p_w = hf_hub_download("lerobot/libero", f"videos/observation.images.image2/chunk-000/file-{vfi:03d}.mp4", repo_type="dataset")
        print(f"  -> [{idx_s}/{len(eps_by_vshard)}] 解码 {args.suite} 分片 file-{vfi:03d}.mp4 ({len(ep_list)} eps)...", flush=True)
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
            task_ids_all[cursor : cursor + length] = suite_ep_to_tid[ei]
            cursor += length

        front_mm.flush()
        wrist_mm.flush()

    assert cursor == total_frames
    del front_mm, wrist_mm
    np.save(out_dir / "states.npy", states_all)
    np.save(out_dir / "actions.npy", actions_all)
    np.save(out_dir / "ep_ids.npy", ep_ids_all)
    np.save(out_dir / "task_ids.npy", task_ids_all)

    meta = {
        "suite": args.suite,
        "num_tasks": 10,
        "num_episodes": len(suite_eps),
        "num_frames": int(total_frames),
        "img_h": img_h,
        "img_w": img_w,
        "task_frame_counts": {int(t): int((task_ids_all == t).sum()) for t in range(10)},
        "tasks": suite_tasks_meta,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[LIBERO-Prep Done] {args.suite} 耗时 {time.time()-t0:.1f}s | {len(suite_eps)} eps / {total_frames} frames -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
