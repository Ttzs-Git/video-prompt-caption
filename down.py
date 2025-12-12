from huggingface_hub import snapshot_download
import os

# 你想要下载的模型ID
# export HF_ENDPOINT="https://hf-mirror.com"
repo_id = "LanguageBind/Video-LLaVA-7B-hf"

# 你想将模型保存在本地的路径
local_dir = "models/Video-LLaVA-7B-hf"

# 确保目录存在
os.makedirs(local_dir, exist_ok=True)

print(f"开始从镜像源下载模型 {repo_id} 到 {local_dir}...")

# snapshot_download 会下载仓库中的所有文件
# resume_download=True 确保了如果下载中断，下次可以继续
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,  # 建议设为 False，直接保存文件
    resume_download=True  # 开启断点续传
)

print("模型下载完成！")