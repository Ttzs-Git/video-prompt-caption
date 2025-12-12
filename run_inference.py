import av
import numpy as np
from transformers import VideoLlavaProcessor, VideoLlavaForConditionalGeneration

def read_video_pyav(container, indices):
    frames = []
    container.seek(0)
    start_index = indices[0]
    end_index = indices[-1]
    for i, frame in enumerate(container.decode(video=0)):
        if i > end_index:
            break
        if i >= start_index and i in indices:
            frames.append(frame)
    return np.stack([x.to_ndarray(format="rgb24") for x in frames])

# --- 定义您的本地模型路径 ---
# 将这里的路径替换为您在第二步中创建的文件夹路径
LOCAL_MODEL_PATH = "/data1/ttzs/video_prompt/models/Video-LLaVA-7B-hf" 

# --- 从本地路径加载模型和处理器 ---
# 您需要修改下面这两行
model = VideoLlavaForConditionalGeneration.from_pretrained(LOCAL_MODEL_PATH)
processor = VideoLlavaProcessor.from_pretrained(LOCAL_MODEL_PATH)

prompt = "USER: <video>Describe the main action in this video in detail? ASSISTANT:"
video_path = "/data1/ttzs/video_prompt/sample.mp4" # 请确保这个视频文件存在
container = av.open(video_path)

# sample uniformly 8 frames from the video
total_frames = container.streams.video[0].frames
indices = np.arange(0, total_frames, total_frames / 8).astype(int)
clip = read_video_pyav(container, indices)

inputs = processor(text=prompt, videos=clip, return_tensors="pt")

# Generate
generate_ids = model.generate(**inputs, max_new_tokens=100)
print(processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])