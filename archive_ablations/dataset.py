import os
from typing import Dict, Tuple
import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from torch.utils.data import Dataset


def decode_video_frames(mp4_path: str, total_frames: int, stride: int, out_h: int, out_w: int) -> np.ndarray:
    """用 PyAV 顺序解码 MP4 视频，按 stride 抽帧并缩放到 (out_h, out_w)"""
    container = av.open(mp4_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    frames = []
    for idx, frame in enumerate(container.decode(stream)):
        if idx >= total_frames:
            break
        if idx % stride == 0:
            rgb = frame.to_ndarray(format="rgb24")
            im = Image.fromarray(rgb).resize((out_w, out_h), Image.BILINEAR)
            frames.append(np.asarray(im, dtype=np.uint8))
    container.close()
    return np.stack(frames, axis=0)  # (N, H, W, 3)


def prepare_cache(
    dataset_dir: str,
    cache_path: str,
    stride: int = 2,
    img_h: int = 144,
    img_w: int = 192,
) -> Dict[str, np.ndarray]:
    """首次运行把全部已下载轨迹的视频 (file-000 + file-001...) + 6 轴状态/动作打包缓存到 cache_path"""
    if os.path.exists(cache_path):
        print(f"[Dataset] 直接加载缓存: {cache_path}")
        return dict(np.load(cache_path))

    ep_meta = pq.read_table(os.path.join(dataset_dir, "meta", "episodes", "chunk-000", "file-000.parquet"))
    fi_list = ep_meta["videos/observation.images.front/file_index"].to_pylist()
    lengths = ep_meta["length"].to_pylist()

    avail_files = sorted(set(fi_list))
    used_files = [
        fi for fi in avail_files
        if os.path.exists(os.path.join(dataset_dir, "videos", "observation.images.front", "chunk-000", f"file-{fi:03d}.mp4"))
        and os.path.exists(os.path.join(dataset_dir, "videos", "observation.images.wrist", "chunk-000", f"file-{fi:03d}.mp4"))
    ]
    used_ep_mask = [fi in used_files for fi in fi_list]
    num_eps = sum(used_ep_mask)
    total_raw_frames = sum(l for l, m in zip(lengths, used_ep_mask) if m)

    print(
        f"[Dataset] 首次运行：正在解码 {num_eps} 条轨迹 ({len(used_files)} 个视频分片, "
        f"stride={stride}, size={img_h}x{img_w})..."
    )

    data_tbl = pq.read_table(os.path.join(dataset_dir, "data", "chunk-000", "file-000.parquet"))
    states_raw = np.stack(data_tbl["observation.state"].to_pylist()[:total_raw_frames]).astype(np.float32)
    actions_raw = np.stack(data_tbl["action"].to_pylist()[:total_raw_frames]).astype(np.float32)
    ep_ids_raw = data_tbl["episode_index"].to_numpy()[:total_raw_frames].astype(np.int32)
    frame_idx_raw = data_tbl["frame_index"].to_numpy()[:total_raw_frames].astype(np.int32)

    init_pose_mean = states_raw[frame_idx_raw == 0].mean(axis=0).astype(np.float32)

    front_parts, wrist_parts = [], []
    for fi in used_files:
        n_frames_fi = sum(l for l, f_idx in zip(lengths, fi_list) if f_idx == fi)
        front_mp4 = os.path.join(dataset_dir, "videos", "observation.images.front", "chunk-000", f"file-{fi:03d}.mp4")
        wrist_mp4 = os.path.join(dataset_dir, "videos", "observation.images.wrist", "chunk-000", f"file-{fi:03d}.mp4")
        print(f"  -> 解码分片 file-{fi:03d} ({n_frames_fi} 原始帧)...", flush=True)
        front_parts.append(decode_video_frames(front_mp4, n_frames_fi, stride, img_h, img_w))
        wrist_parts.append(decode_video_frames(wrist_mp4, n_frames_fi, stride, img_h, img_w))

    front_imgs = np.concatenate(front_parts, axis=0)
    wrist_imgs = np.concatenate(wrist_parts, axis=0)

    # 按分片同样 stride 对齐状态/动作（避免分片边界奇偶错位）
    st_parts, act_parts, ep_parts = [], [], []
    offset = 0
    for fi in used_files:
        n_frames_fi = sum(l for l, f_idx in zip(lengths, fi_list) if f_idx == fi)
        st_parts.append(states_raw[offset : offset + n_frames_fi : stride])
        act_parts.append(actions_raw[offset : offset + n_frames_fi : stride])
        ep_parts.append(ep_ids_raw[offset : offset + n_frames_fi : stride])
        offset += n_frames_fi

    states = np.concatenate(st_parts, axis=0)
    actions = np.concatenate(act_parts, axis=0)
    ep_ids = np.concatenate(ep_parts, axis=0)

    n = min(len(front_imgs), len(wrist_imgs), len(states))
    pack = {
        "front": front_imgs[:n],
        "wrist": wrist_imgs[:n],
        "states": states[:n],
        "actions": actions[:n],
        "ep_ids": ep_ids[:n],
        "init_pose_mean": init_pose_mean,
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.savez(cache_path, **pack)
    print(f"[Dataset] 缓存完成！共 {num_eps} 条轨迹, {n} 帧 ({img_h}x{img_w})，已保存到 {cache_path}")
    return pack


class SO101Dataset(Dataset):
    """输出 (front_img, wrist_img, state_12d, action_chunk_16x6)"""
    def __init__(
        self,
        dataset_dir: str,
        cache_path: str = "./data/so101_blue_cube_200ep_144x192.npz",
        chunk_size: int = 16,
        stride: int = 2,
        img_h: int = 144,
        img_w: int = 192,
    ):
        self.chunk_size = chunk_size
        pack = prepare_cache(dataset_dir, cache_path, stride=stride, img_h=img_h, img_w=img_w)

        self.front = pack["front"]
        self.wrist = pack["wrist"]
        self.ep_ids = pack["ep_ids"]
        self.init_pose_mean = pack["init_pose_mean"]

        raw_states = pack["states"]
        raw_actions = pack["actions"]
        self.state_mean = raw_states.mean(axis=0).astype(np.float32)
        self.state_std = np.maximum(raw_states.std(axis=0), 1e-3).astype(np.float32)
        self.action_mean = raw_actions.mean(axis=0).astype(np.float32)
        self.action_std = np.maximum(raw_actions.std(axis=0), 1e-3).astype(np.float32)

        self.states = (raw_states - self.state_mean) / self.state_std
        self.actions = (raw_actions - self.action_mean) / self.action_std

        self.ep_starts: Dict[int, int] = {}
        self.ep_ends: Dict[int, int] = {}
        for i, e in enumerate(self.ep_ids):
            ei = int(e)
            if ei not in self.ep_starts:
                self.ep_starts[ei] = i
            self.ep_ends[ei] = i

        print(
            f"[Dataset] 就绪！轨迹数={len(self.ep_ends)}, 帧数={len(self.front)}, "
            f"图像={self.front.shape[1]}x{self.front.shape[2]}, chunk_size={chunk_size}"
        )

    def stats(self) -> Dict[str, np.ndarray]:
        return {
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "action_mean": self.action_mean,
            "action_std": self.action_std,
            "init_pose_mean": self.init_pose_mean,
            "img_h": int(self.front.shape[1]),
            "img_w": int(self.front.shape[2]),
        }

    def __len__(self) -> int:
        return len(self.front)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        front = torch.from_numpy(self.front[idx]).permute(2, 0, 1).float() / 255.0
        wrist = torch.from_numpy(self.wrist[idx]).permute(2, 0, 1).float() / 255.0
        ei = int(self.ep_ids[idx])
        prev_idx = max(idx - 1, self.ep_starts[ei])
        st_pos = self.states[idx]
        st_vel = (self.states[idx] - self.states[prev_idx]) * 5.0
        state = torch.from_numpy(np.concatenate([st_pos, st_vel], axis=0))
        ep_end = self.ep_ends[ei]
        act_indices = [min(idx + k, ep_end) for k in range(self.chunk_size)]
        action_chunk = torch.from_numpy(self.actions[act_indices])
        return front, wrist, state, action_chunk
