# DiffTHG 验证运行日志

每次验证运行一行：日期 | 内容 | 参数 | 结果 | 结论。
（将来即论文补充材料。）

| 日期 | 内容 | 参数/输入 | 结果 | 结论 |
|---|---|---|---|---|
| 2026-08-07 | 查新 | arXiv physics.optics 全量至 2026-08-06 + Scholar + GitHub | 无可微体块 χ⁽²⁾ 级联先例；最近邻为 FNO/LSTM 代理模型 | 未撞车；卖点改为"物理可微"，见 ../查新报告.md |
| 2026-08-07 | LBO Sellmeier 双源交叉 | Kato 系（厂商页）vs Hanson-Dick 1991（RII），1064/532/355 nm × 3 轴 | 差异 3e-5 ~ 1.8e-3，最大在 nz@355nm；nx@1064 差 1.1e-3 | 文献拟合本身在 1e-3 量级不一致；默认集必须由 SNLO QMIX 仲裁（待用户读数） |
| 2026-08-07 | dn/dT 公式检查 | 厂商线性公式，3 轴 × 3 波长 | dnx/dT = +3.0e-7 /K @532nm（正值）；其余为负 | 公式在 λ<0.61µm 给正 dnx/dT，符号待 QMIX 温度调谐核对 |
| 2026-08-07 | JAX x64 autodiff 冒烟 | grad(sin(t²)) @ t=2 vs 解析 | 误差 0.0 | 环境就绪 |
| 2026-08-07 | SHG 简并因子锁死（并行会话完成，PW-mix-LP 首点） | 100 W/束 cw, d=1mm FWHM, L=10mm, Δk=0（fixture pwmixlp_lbo_shg1064.json） | η_SNLO=1.12063e-4 vs 解析预测 1.12082e-4，偏差 0.017%；S_o 与辐照度换算同时验证 <0.02% | 无耗尽极限下 Γ²=8π²d²I_tot/(ε0cn³λ1²) 约定与 SNLO 一致，无额外 1/2；饱和区验证待高功率点。SNLO 必须从 C:\SNLO 运行（中文路径秒退） |
| 2026-08-07 | Sellmeier 仲裁（QMIX 读数到位） | 用户提供 QMIX RefInd @293K：8 个折射率测点 + 6 个 dn/dT 测点 | 经典 Chen/Castech 系系数与 SNLO 全部 8 点吻合 <6e-7（6 位输出位全对）；kato 系差 3e-4、hanson_dick 差 1.6e-3；dn/dT 厂商线性公式与 SNLO 6 点全部精确吻合（含 +2.9968e-7@532 正值） | "snlo" 集设为默认，oracle 同源确认；dnx/dT@532 正值为真 |
| 2026-08-07 | 相位匹配角 oracle 对标 | 用默认 Sellmeier 解 XY 面 Type I PM 角 | SHG: 解得 φ=11.6°（QMIX 11.6°）✓；SFG: 解得 φ=37.2°（QMIX 37.2°）✓；SFG 三波相速折射率 [1.605,1.622,1.616] 逐项复现 ✓ | 材料模块+相位匹配机制与 SNLO 同源等价；QMIX 相位匹配数据存 qmix_phasematch_lbo.json |
| 2026-08-07 | A 档积分器解析验收 | RK4+scan；κ 取 1 pm/V、n≈1.6、L=10mm 量级 | Manley-Rowe 残差 <1e-10 ✓；能量守恒 <1e-12 ✓；无耗尽 sinc²（复数逐点，含零点附近）<1e-6 ✓；深耗尽 tanh 解析解（γL≈1.6）err<1e-9 ✓；dz 减半变化 <1e-3 ✓；autodiff vs 中心差分（∂/∂Δk, ∂/∂L）<1e-6 ✓ | 积分器正确且可微；SHG 简并因子/绝对归一化仍待第 2 步 SNLO 闸门锁死 |
| 2026-08-07 | SNLO 环境打通 | newmix.exe SNLO.w3 512m | 中文路径下秒退；复制到 C:\SNLO 后正常 | APL+Win 不支持非 ASCII/空格工作目录；开始菜单快捷方式指向已删除的旧路径，作废 |
| 2026-08-07 | **SNLO PW-mix-LP 对标（无耗尽点）** | LBO Type I SHG 1064→532 cw；n₁=n₂=n₃=1.60538、Δk=0、L=10 mm、d_eff=1 pm/V、光斑 1 mm FWHM、每束红波 100 W、300 z 步 | I_in 8825 W/cm²/束（我方 8825，偏差 0.005%）；S_o 1.575E8（我方 1.5748E8，0.019%）；η 1.1206e-4（我方 1.1208e-4，**0.017%**）；能量守恒在 4 位显示精度内成立 | **SHG 简并因子约定锁死**：Type I 写成 red1=red2 三波形式、I_total 取两束之和、Γ²=8π²d²I_total/(ε₀cn³λ₁²)，无额外 1/2 因子。仅锁死无耗尽极限，饱和区待高功率点 |
| 2026-08-07 | SNLO 单位陷阱 | PW-mix-LP `Energy (J) or Power (W)` 栏 | 脉宽=0→瓦特；脉宽≠0→焦耳。脉宽 1 ns 时填 1.0E2 被读成 100 J → 1e13 W/cm² → Limit error | 该栏单位由 `Pulse duration` 隐式切换，是 Limit error 的唯一诱因；已记入 fixture 的 `_UNITS_TRAP` |
