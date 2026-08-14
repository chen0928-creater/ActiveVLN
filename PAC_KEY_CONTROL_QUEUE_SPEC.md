# PAC-GRPO关键对照自动队列

日期：2026-08-01

## 目的

当前Full PAC从官方RL350模型权重继续训练100 step。本队列在其成功结束后，先做CPU分析，再依次补齐能够定位因果来源的两个关键对照。任何上游任务机械失败都停止队列，不会继续占GPU。

## 三个分支

| 分支 | 6+2 Frontier | Navigation/Completion AMR | Anchor forward | Anchor梯度 |
|---|---:|---:|---:|---:|
| Full PAC | 有 | 有 | 有 | 自适应lambda |
| PAC-Sham | 有 | 有 | 有 | `lambda=0` |
| Vanilla | 无 | 无 | 无 | 无 |

三组均使用：

- 官方RL350 model-only checkpoint；
- fresh optimizer；
- seed 2026；
- R2R train 4000；
- batch 8、group size 4；
- success reward 15、nDTW reward 0；
- normal budget `min(2*GT,120)`、40 turns、最多2次官方采样；
- 固定613条官方协议评测，step50/100；
- 同一个确定性step0结果，不重复消耗GPU评测。

PAC-Sham仍执行与Full相同的anchor收集、选择、因果forward与token成本记录，只把dual init/lr/max全部固定为0。因此Full与Sham的主要训练差异是Anchor约束梯度，而不是额外forward成本。

## 自动流程

```text
等待Full PAC controller成功结束
-> CPU分析step0/50/100 paired bootstrap与PAC drift/violation
-> PAC-Sham 100 step
-> Vanilla continuation 100 step
-> CPU三方paired bootstrap与机制归因
-> 输出机器可读decision和Markdown
```

队列只在GPU 0、1、2、3均空闲时启动下一分支。发现占用时只等待，不停止任何进程。

## 自动判定

- Full同时明显超过Sham和Vanilla：允许进入完整1839确认；
- Sham明显超过Full：Anchor约束或锚点选择有害；
- Vanilla明显超过Sham：Frontier/AMR数据层有害；
- Full超过Sham但低于Vanilla：Anchor能止损，但完整数据层仍有害；
- 差异不足：停止昂贵自动训练，先做paired episode诊断。

自动门槛为SR至少`+1.0 pp`且paired bootstrap `P(delta>0)>=0.80`。完整SFT到350不会在没有因果对照和完整1839确认的情况下自动启动。

## 入口与输出

队列入口：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/queue_activevln_pac_key_controls.sh
```

分析输出：

```text
/userdata/chenkq/rae_vln/logs/activevln_pac_key_controls/analysis/
```
