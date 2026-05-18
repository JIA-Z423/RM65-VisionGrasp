# gripper_control 模块说明

`gripper_control/` 负责 RM65 末端 DH-ROBOTICS 夹爪的初始化、开合、状态读取和“夹到物体后停止并保持”。机械臂位姿运动由 `robot_control/` 负责。

当前现场默认按 PGI 系列夹爪使用，常用配置为：

- `modbus_port=0`
- `baudrate=115200`
- `device_id=1`

## 推荐入口

- `gripper_cli.py`：通用命令行入口。
- `gripper_open.py`：打开夹爪。
- `gripper_close.py`：闭合夹爪到目标位置。
- `gripper_close_until_object.py`：持续闭合，检测到夹到物体后停止并保持。
- `gripper_status.py`：读取初始化状态、夹爪状态和当前位置。
- `gripper_hold.py`：把当前位置回写为目标位置，用于显式保持。

根目录 `dh_gripper.py` 是兼容入口，实际实现位于本目录。

## 使用示例

查看状态预览：

```bash
python gripper_control/gripper_cli.py --command status --rm_host 192.168.10.18
```

真实读取状态：

```bash
python gripper_control/gripper_cli.py \
  --command status \
  --rm_host 192.168.10.18 \
  --execute
```

夹到物体后停止：

```bash
python gripper_control/gripper_cli.py \
  --command close_until_object \
  --rm_host 192.168.10.18 \
  --force 50 \
  --speed 30 \
  --execute
```

## 安全约定

- 默认 dry-run，不连接真实 RM65。
- 只有显式加 `--execute` 才会通过 RM65 SDK 写 Modbus 寄存器。
- 更换指尖或行程后，需要先按夹爪手册完成初始化和保存配置。
- 抓取闭环中应先由 `robot_control/` 移动到目标上方，再调用夹爪动作。
