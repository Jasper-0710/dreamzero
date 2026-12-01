# 实机部署：独立服务项目启动 DreamZero，机器人 HTTP 直连

本次适配位于 `/home/ubuntu/Desktop/code/VLA/aloha_vla_server`：

- DreamZero：新增 **`serve_dreamzero.sh`**、`dreamzero_checkpoint.py`、`dreamzero_http.py`、`dreamzero_server.py`，默认端口 **8001**。
- ACT：保留原 `serve.sh`、ACT 加载器和默认8000，未改其启动/推理逻辑。
- 共用 `aloha.vla.v1` HTTP 协议，**不共用模型实例、checkpoint、训练统计或 Python 环境**。
- 服务项目负责接入，DreamZero 仓库负责原模型实现/权重恢复；机器人不需要模型权重。

```text
机器人 Ubuntu（三相机 + 双臂状态）
          |
          | HTTP 直连 http://192.168.2.40:8001
          v
服务器 aloha_vla_server / serve_dreamzero.sh
          -> DreamZero 原仓库 + 指定 checkpoint + 配套训练统计
          -> 返回原生 24×14 绝对动作（50Hz）
          |
机器人：只读输出预测，不下发电机动作

笔记本/个人主机：SSH、日志与人工管理，不做数据中转
```

详细部署文档在服务项目 **`DREAMZERO.md`**。下面是本任务的一组直接可用命令。

注意：本机服务项目目录是 `aloha_vla_server`（下划线），服务器实际项目根目录是 `/data1/wp_ws/aloha-vla-server`（横杠）。在服务器项目根目录运行 `serve_dreamzero.sh`，不是进入其中的 `aloha_vla_server/` Python 包目录。

## 1. 本机同步到服务器

独立服务代码（不上传权重、不改服务器 ACT 权重目录）：

```bash
rsync -av --exclude='.git/' --exclude='__pycache__/' --exclude='*.pyc' \
  /home/ubuntu/Desktop/code/VLA/aloha_vla_server/ \
  omnisky@192.168.2.40:/data1/wp_ws/aloha-vla-server/
```

同步 DreamZero 的两个兼容文件，复用此前验证过的单卡加载器：

```bash
cd '/home/ubuntu/Desktop/file/感知决策部门/work_RESEARCH/code/dreamzero'
rsync -av ws/src/inference/serve_pillow.py \
  omnisky@192.168.2.40:/data1/wp_ws/dreamzero-git/ws/src/inference/
rsync -av ws/src/evaluation/pillow_eval_policy.py \
  omnisky@192.168.2.40:/data1/wp_ws/dreamzero-git/ws/src/evaluation/
```

新增内容仅包括 torch 导入前的显式 GPU 选择，以及 Wan/tokenizer 可选 CLI 路径覆盖；不改变训练统计、LoRA 合并或动作恢复算法。

**两个 DreamZero 文件必须一起同步，不能只更新独立服务项目。** 如果预检报 `serve_pillow has no attribute select_gpu`，说明服务已经找到 DreamZero 仓库，但其中的加载器还是旧版本；如果只补这个文件，旧版 `recipe()` 也可能不接受 `wan_override` / `tokenizer_override`。按上面的两条 `rsync` 更新接口即可，无需重训或修改 checkpoint。

## 2. 服务器预检

示例沿用已测过 benchmark 的 `flip_150_lora_4000_swanlab_01/checkpoint-4000`，不是声称它是最佳节点：

```bash
cd /data1/wp_ws/aloha-vla-server
./serve_dreamzero.sh \
  --python /data1/wp_ws/envs/dreamzero/bin/python \
  --dreamzero-root /data1/wp_ws/dreamzero-git \
  --checkpoint checkpoints/flip_150_lora_4000_swanlab_01/checkpoint-4000 \
  --train-data data/flip_150_dz_train \
  --check-only
```

只校验文件头和训练统计，不加载 GPU、不启动端口。相对路径都以 `--dreamzero-root` 为基准。原始基座/Wan/tokenizer位置变化时，用 `--base`、`--wan`、`--tokenizer` 指定新位置。

## 3. 服务器启动（内网直连）

```bash
./serve_dreamzero.sh \
  --python /data1/wp_ws/envs/dreamzero/bin/python \
  --dreamzero-root /data1/wp_ws/dreamzero-git \
  --checkpoint checkpoints/flip_150_lora_4000_swanlab_01/checkpoint-4000 \
  --train-data data/flip_150_dz_train \
  --gpu 1 --host 0.0.0.0 --port 8001 --weight-mode bf16
```

无需 export，不用 torchrun；选择一张已分配且空闲的物理GPU 1–6。等出现 `ALOHA VLA READY dreamzero` 后继续。默认监听回环，显式指定内网IP/0.0.0.0才提供直连。无认证/TLS，只能用于可信、有访问控制的内网，不要开放公网；本程序不修改防火墙。

## 4. 机器人端先握手，再只读预测

机器人沿用 `/home/robot/Desktop/code/aloha_vla_client`，不需要搬模型。先检查路由可达；无需SSH隧道：

```bash
cd /home/robot/Desktop/code/aloha_vla_client
./run.sh --backend http --endpoint http://192.168.2.40:8001 \
  --timeout 30 --probe
```

应看到 `model_id` 为 `dreamzero-...`、`step=4000`、`action_shape=[24,14]`、`fps=50`。模型切换后重新启动客户端握手。

保持相机和从臂状态驱动已启动，使用录制时的相同视角/标定，在机器人ROS环境请求一次：

```bash
./run.sh --backend http --endpoint http://192.168.2.40:8001 \
  --timeout 30 \
  --prompt 'Flip the pillow over so the side with the red tape faces up.' \
  --once
```

该通用客户端实时采集依赖机器人原有 `/home/robot/aloha_pillow_inference` 观测模块；路径不同用 `--legacy-root`。只采集和打印预测，不执行；无需轨迹回放/新建电机控制程序。也可先用 `--episode /原始录制/episode_000091.parquet --row 216` 代替 `--once`，不依赖ROS。空prompt使用固定训练指令；其他任务指令会拒绝，不会静默忽略。

## 5. 当前验收边界

- 原生24帧不补成50帧；输出是绝对关节目标，不能再次加state。
- 夹爪输出仍是录制主臂标签归一化值，不是从臂电机弧度；机器人执行器需按录制标定正确处理。
- 每次预测重置历史，是独立窗口shadow，不是跨请求自回归控制器。
- 当前约4.36秒产生0.48秒动作，尚不满足连续控制。30秒timeout只是方便只读诊断，不是实机动作可接受时限。
- 本次不增加执行器、限位/速度/加速度保护、动作过期拒绝、看门狗或急停逻辑；这些均需实机控制阶段另行实现和验收。
- 只读CPU测试不能证明真实模型能加载、显存足够、ROS观测正确或实机翻枕头成功。

旧 `serve_pillow.py`（127.0.0.1:8766）和 `pillow_client.py` 仍可用于原来的shadow/精度benchmark，不要把它们的 `/predict` 二进制协议与新的 `/v1/predict` JSON协议混用。
