# Scripts 工具索引

`scripts/` 现在只保留原型系统运行和调试直接相关的工具。推荐从仓库根目录执行，例如：

```bash
python scripts/save_current_yolo_sam_overlay.py
```

## 实时服务

- `foundationpose_live_service.py`：单进程独占相机，提供实时位姿和录制服务。
- `foundationpose_live_client.py`：调用实时服务的客户端示例。

## 相机与检测预览

- `preview_second_kinect_yolo.py`：预览第二台 Azure Kinect 的实时 YOLO 检测结果。
- `record_azure_kinect_mkv_and_mp4.py`：录制 Azure Kinect MKV，并导出可查看的 MP4。

## 当前帧导出

- `save_current_yolo_sam_overlay.py`：保存当前 YOLO + SAM 分割叠图。
- `save_current_foundationpose_6d_overlay.py`：保存当前 FoundationPose 6D 位姿叠图。
- `save_realtime_like_foundationpose_6d_overlay.py`：保存接近实时界面风格的 6D 位姿叠图。

## 约定

- 论文图、轨迹图和旧后处理展示脚本已归档到 `temp/archive_cleanup_20260517/prototype_final_review/paper_dp3_and_visual_tools/`。
- 脚本默认输出仍建议写入 `temp/`。
- 涉及真实相机、机械臂或夹爪的脚本，运行前先确认设备连接和工作空间安全。
