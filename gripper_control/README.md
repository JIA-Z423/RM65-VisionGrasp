# DH 夹爪控制

`gripper_control/dh_gripper.py` 实现 DH-ROBOTICS 夹爪的初始化、开合、读取状态、夹住物体后停止并保持。抓取主程序复用该接口，在 `config.local.yaml` 的 `gripper` 和 `gripper_actions` 中选择 Modbus 及动作参数。

单独检查夹爪使用 `gripper_control/gripper_cli.py`。根目录的 `dh_gripper.py` 也提供兼容入口。命令为 `status`、`open`、`close`、`close_until_object` 和 `hold`。独立工具的参数可用 `--help` 查看。

```bash
python -m gripper_control.gripper_cli status
python -m gripper_control.gripper_cli status --rm_host RM65_IP --execute
python -m gripper_control.gripper_cli close_until_object \
  --rm_host RM65_IP --force 50 --speed 30 --execute
```

默认预览，显式增加 `--execute` 后连接控制器。现场默认 Modbus 端口 0、波特率 115200、设备地址 1。更换指尖或行程后按夹爪手册初始化并保存参数。
