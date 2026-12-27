from huggingface_hub import snapshot_download

# 1. 从 Hugging Face 在线下载官方 MuJoCo SO-101 仿真环境
#    https://huggingface.co/lerobot/so101-tabletop-mujoco
snapshot_download(
    repo_id="lerobot/so101-tabletop-mujoco",
    repo_type="model",
    revision="4684f500b94d07194f2c860314c4e27cb9349e8c",
    local_dir="./so101_env",
)

# 2. 从 Hugging Face 在线下载官方 200 条蓝块抓取演示数据集
#    https://huggingface.co/datasets/lerobot/so101_sim_blue_cube
snapshot_download(
    repo_id="lerobot/so101_sim_blue_cube",
    repo_type="dataset",
    local_dir="./data/so101_sim_blue_cube",
)
print("All remote assets downloaded successfully!")
