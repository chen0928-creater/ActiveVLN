# Task-Signal-Deficit V14：快速 task 获取与连续结构补偿

## 直接证据

V6 官方613在 step100 后进入主平台：45.188%（100）、44.698%（150）、
45.351%（200）、45.514%（250）。训练侧正常参考组的单位 sampled-token
正向 task 更新能量同步从约0.24--0.25下降到0.214（140）、0.194（160）和
0.157（200）。因此 V13 等到约330才根据K组成切换，明显过晚。

V9从同一V6 step350继续50步，把SR从48.124%提高到50.408%，证明有序物理
milestone的单次token信用在task信号衰减阶段有效。V12从训练前期持续加入强
结构目标并执行参数梯度投影，step50只有39.641%，不能用于前期。

## V14机制

每10步仅使用最近50步的Uniform/reference initial groups，计算：

```text
eta_task = sum(success-positive advantage^2) / sum(sampled policy tokens)
```

第一个完整窗口建立在线高效task锚点。后续窗口只有在80%置信度下显著优于
锚点时才提高锚点；显著低于锚点并连续满足已有promotion_windows=2时，开始
结构补偿。强度不是固定超参数：

```text
lambda_scale = sqrt(max(0, 1 - (eta_current / eta_anchor)^2))
```

普通task advantage始终完整保留，并随纯task信号缺口单调增加原始V9
milestone advantage。这不是严格能量守恒等式，因为task和structural
advantage不保证正交。若task信号在80%置信度下恢复并连续满足已有
rollback_windows=3，则关闭补偿并刷新锚点。

## 严格边界

- 不读取613或任何验证指标；
- 不设置固定step切换点；
- 定向Main/Probe不能给控制器投票；
- 控制器只读取结构信用加入前保存的`task_expand_numerator`，字段缺失时
  fail-closed，绝不回退到combined `e_expand_numerator`；
- 不做梯度snapshot、第二次backward、cosine gate或参数投影；
- Frontier仍只使用task信号，结构信用不能改变自己的采样目标；
- reward、PPO、RBS、Route-CVaR、预算、seed和官方613协议保持V6/V9不变；
- replay物理/上下文一致，replay prefix策略loss为0。

## 必须记录

`structural_milestone_evidence.jsonl`保存每个窗口的task效率、标准误、锚点、
衰减/恢复概率、连续窗口计数、连续结构scale和真正进入actor的结构token。
`structural_gradient_evidence.jsonl`不得生成。

启动：

```bash
bash scripts/run_activevln_task_signal_deficit_v14_350_controller.sh
```
