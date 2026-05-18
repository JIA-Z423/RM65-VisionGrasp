# robot_control 模块说明

`robot_control/` 负责消费 FoundationPose 输出的 `base` 坐标系位姿，并生成或执行 RM65 机械臂抓取动作。视觉识别本身由根目录主入口 `mutil_track_low_latency.py` 完成。

## 保留入口

- `get_foundationpose_all_part_poses.py`：调用实时位姿链路并导出零件位姿 JSON。
- `move_rm65_above_new_part.py`：通用抓取原型入口，支持读取位姿 JSON，也支持通过 `--use_live_pose` 直接调用视觉链路完成“识别位姿 -> 抓取”。
- `part_grasp_utils.py`：零件抓取方向、长短边、姿态转换等共享工具。

历史分零件、完整流程和论文实验风格脚本已移动到 `temp/archive_cleanup_20260517/prototype_final_review/robot_control_legacy_sequences/` 复审。

## 输入约定

控制脚本推荐读取 `base` 坐标系下的 4x4 位姿矩阵：

```json
{
  "base": {
    "combustion_lining": [
      [1.0, 0.0, 0.0, 0.10],
      [0.0, 1.0, 0.0, 0.20],
      [0.0, 0.0, 1.0, 0.03],
      [0.0, 0.0, 0.0, 1.0]
    ]
  }
}
```

其中平移单位为米。机械臂运动脚本内部会转换为毫米级目标点。

## 使用示例

导出当前零件位姿：

```bash
python robot_control/get_foundationpose_all_part_poses.py \
  --target_part_names combustion_lining \
  --send_pose_frame base \
  --output_json_file temp/pose.json
```

预览抓取动作：

```bash
python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --pose_json_file temp/pose.json \
  --rm_host 192.168.10.18
```

真实执行时增加：

```bash
--enable_grasp --execute
```

一条命令完成视觉取位姿并抓取预览：

```bash
python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --use_live_pose \
  --vision_device_id 1 \
  --vision_init_mask_source sam \
  --rm_host 192.168.10.18 \
  --enable_grasp
```

真实执行时同样追加 `--execute`。

## 安全约定

- 默认 dry-run，只打印动作计划。
- `--execute` 会连接真实机械臂，执行前必须确认急停、工作空间、末端工具和目标高度。
- 抓取高度、偏移和释放位置需要针对当前零件、工装和夹爪重新验证。
- 如果手眼标定发生变化，必须重新验证 `T_base_obj` 输出后再执行抓取。
