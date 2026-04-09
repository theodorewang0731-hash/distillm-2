# Multi-Projection Compensation Chart Distillation

## Positioning

本文档定义项目中 `Mercator` 方法第二版的设计：

- 名称：`Multi-Projection Compensation Chart Distillation (MPCCD)`
- 方法定位：在同一 latent spherical chart 上联合使用多种经典地图投影与球面几何不变量
- 当前状态：本地方法设计与插件化分期骨架，作为 `Mercator V2` 预备版本，尚未接入现有 trainer 主线

该方法不是把 hidden states 直接回归成欧式特征，也不是把现成的通用蒸馏机制拼接在一起。
它的出发点是：

1. 将 teacher hidden trajectory 解析为 latent spherical chart
2. 一旦 `(lambda, phi)` 被给定，后续所有分支都严格按地图投影或球面几何公式构造
3. student 对齐的是 teacher 在 multi-projection chart family 下的结构不变量

## 1. 方法总定义

对每个已对齐的 anchor layer，我们先从 teacher 的 valid-token hidden trajectory 中诱导出一组潜在球面坐标 `(lambda, phi)`。其中 `lambda` 由有效 token 顺序解析给出，`phi` 由 hidden trajectory 的横向结构偏离解析得到。基于同一组潜在坐标，不只构造一张 Mercator 图，而是同时施加三类互补约束：Mercator 分支负责局部共形主结构，Lambert Cylindrical Equal-Area 分支负责面积保持补偿，Azimuthal Equidistant 分支负责相对中心的球面径向保持。最终，student 不是去回归 raw hidden，而是匹配 teacher 在多投影 chart family 下的共形、面积与径向不变量。

## 2. 潜在球面坐标构造

### 2.1 Layer Alignment

单 teacher、单 student。
anchor layer 采用单调深度映射：

```text
m(l) = round( l * (L_T - 1) / (L_S - 1) )
```

### 2.2 Longitude

对 batch 中第 `i` 个样本，记有效 token 长度为 `T_i`。横向坐标由有效 token 顺序解析给出，不学习：

```text
lambda_t = pi * ( 2t / (T_i - 1) - 1 ),   t = 0, 1, ..., T_i - 1
```

若 `T_i = 1`，则定义 `lambda = [0]`。

这里，`lambda` 表示序列方向。

### 2.3 Teacher Latitude

对 teacher 在某个 anchor layer 的有效 hidden trajectory：

```text
H_T = [h_0, h_1, ..., h_(T_i-1)] in R^(T_i x d_T)
```

按解析方式诱导 `phi_T`：

1. 中心化
2. 估计主序列方向 `g`
3. 去掉主方向，得到横向残差 `R_perp`
4. 对 `R_perp` 做 PCA，取第一主轴 `v`
5. 对投影 score 标准化为 `u`
6. 压缩到合法区间：

```text
phi_T = (pi/2 - pole_eps) * tanh(u / c_phi)
```

这里，`phi` 表示横向结构偏离。

### 2.4 Student Latitude

student 侧仍使用独立的 latitude head：

```text
u_S = Linear(LayerNorm(h_S))
phi_S = (pi/2 - pole_eps) * tanh(u_S / c_phi)
```

因此，teacher 与 student 共享同一条 `lambda` 轴，但各自拥有解析或预测得到的纬度坐标。

## 3. 球面度量与面积元

在 latent spherical chart 中，将 `(lambda, phi)` 解释为单位球面上的局部参数化坐标。单位球面的第一基本形式为：

```text
ds^2 = dphi^2 + cos^2(phi) * dlambda^2
```

单位球面的面积元为：

```text
dA_sphere = cos(phi) * dlambda dphi
```

这两个式子给出后续三类分支成立的基础：

- `dphi` 对应南北向微元
- `cos(phi) * dlambda` 对应东西向微元
- 越靠近极区，相同 `Delta lambda` 对应的真实弧长越短

需要强调：

- 这一步是对 hidden trajectory 的解析参数化
- 它不意味着 hidden 真的是地球表面
- 严格性在于：一旦 `(lambda, phi)` 被确定，后续各分支就严格使用经典投影或球面几何公式

## 4. Mercator 主分支

### 4.1 Mercator Coordinates

```text
x_M = lambda
y_M = atanh(sin(phi))
```

导数为：

```text
dy_M / dphi = sec(phi)
```

Mercator 平面度量为：

```text
ds_M^2 = dx_M^2 + dy_M^2
       = dlambda^2 + sec^2(phi) * dphi^2
```

结合球面度量：

```text
ds_M^2 = sec^2(phi) * ds^2
```

因此 Mercator 平面度量与球面度量只差一个标量因子，所以它是共形的，保持局部角度结构。

### 4.2 Geometric Role

Mercator 主分支承担三类主结构角色：

- 约束局部纵向结构位置
- 约束局部方向关系
- 约束沿序列展开的局部演化趋势

teacher / student 的 Mercator 纵坐标定义为：

```text
y_M^T = atanh(sin(phi_T))
y_M^S = atanh(sin(phi_S))
```

### 4.3 Mercator Loss

```text
L_Merc = lambda_y * L_y^M + lambda_a * L_angle^M + lambda_s * L_slope^M
```

其中：

- `L_y^M`：基于 `y_M` 的加权纵坐标对齐
- `L_angle^M`：基于 `(Delta lambda, Delta y_M)` 的局部方向一致性
- `L_slope^M`：基于相邻 token 上 `y_M` 一阶差分的一致性

teacher-side 权重可取：

```text
omega_t^M = clip(sec(phi_t^T), c_max)
```

这里的 `sec(phi)` 不是经验 trick，而是直接来自 Mercator 的局部尺度因子。

## 5. Equal-Area 补偿分支

### 5.1 Lambert Cylindrical Equal-Area Coordinates

```text
x_A = lambda
y_A = sin(phi)
```

导数为：

```text
dy_A / dphi = cos(phi)
```

由球面面积元：

```text
dA_sphere = cos(phi) * dlambda dphi
dy_A = cos(phi) dphi
```

可得平面面积元：

```text
dA_plane = dx_A dy_A = dlambda * (cos(phi) dphi) = dA_sphere
```

所以 `y_A = sin(phi)` 对应的是面积保持坐标。

### 5.2 Equal-Area Loss

teacher / student 的等面积纵坐标定义为：

```text
y_A^T = sin(phi_T)
y_A^S = sin(phi_S)
```

逐 token 的面积补偿损失定义为：

```text
L_EA = sum_t m_t (y_A,t^S - y_A,t^T)^2 / (sum_t m_t + eps)
```

它补偿的是 Mercator 对高 `|phi|` 区域的放大偏向，对齐的是面积保持坐标下的纬向分布位置。

## 6. Band-Mass 分支

### 6.1 Equal-Area Band Construction

因为 `y_A = sin(phi)` 下 `[-1, 1]` 的均匀切分对应单位球面的等面积纬带，所以 band 必须在 `y_A` 上均匀划分。

物理化解释：

- 每个 token 可以视作 latent sphere 上带单位质量的离散粒子
- teacher / student 各自诱导出离散质量分布
- Equal-area 投影保持面积元
- 因而比较各纬带质量，就是比较等面积带上的质量守恒形态

### 6.2 Soft Band Assignment

设划分 `B` 个 band，band 中心为 `mu_b`，宽度为 `sigma_b`，定义：

```text
alpha_{t,b}
=
exp(-(y_A,t - mu_b)^2 / (2 sigma_b^2))
/
sum_{b'} exp(-(y_A,t - mu_{b'})^2 / (2 sigma_b^2))
```

带质量定义为：

```text
M_b^T = sum_t m_t alpha_{t,b}^T / (sum_t m_t + eps)
M_b^S = sum_t m_t alpha_{t,b}^S / (sum_t m_t + eps)
```

损失定义为：

```text
L_band = sum_{b=1}^B (M_b^S - M_b^T)^2
```

该项不是普通 histogram loss，而是建立在等面积带上的离散质量守恒约束。

## 7. Equidistant 分支

### 7.1 Center Selection

对有效 token 序列，选中点：

```text
c = floor((T_i - 1) / 2)
```

定义中心点：

```text
(lambda_0, phi_0^T) = (lambda_c, phi_c^T)
(lambda_0, phi_0^S) = (lambda_c, phi_c^S)
```

### 7.2 Spherical Central Distance

相对中心的大圆距离定义为：

```text
rho_t
=
arccos(
  sin(phi_t) sin(phi_0)
  + cos(phi_t) cos(phi_0) cos(lambda_t - lambda_0)
)
```

分别得到：

```text
rho_t^T
rho_t^S
```

### 7.3 Radial Preservation Loss

```text
L_dist = sum_t m_t (rho_t^S - rho_t^T)^2 / (sum_t m_t + eps)
```

这项对应的是方位等距投影最核心的不变量：从中心点到任意点的球面径向距离保持不变。物理直觉上，可理解为保持从中心点向外传播的等时波前或等半径层结构。

## 8. Total Objective

总损失定义为：

```text
L_total
=
L_task
+
L_Merc
+
beta_1 L_EA
+
beta_2 L_band
+
beta_3 L_dist
```

展开为：

```text
L_total
=
L_task
+
lambda_y L_y^M
+
lambda_a L_angle^M
+
lambda_s L_slope^M
+
beta_1 L_EA
+
beta_2 L_band
+
beta_3 L_dist
```

推荐首轮超参数：

```text
lambda_y = 1.0
lambda_a = 0.5
lambda_s = 0.25
beta_1 = 0.10
beta_2 = 0.05
beta_3 = 0.05
```

解释：

- Mercator 是主分支
- Equal-Area 是一阶补偿
- Band-mass 与 Equidistant 是较弱但必要的全局/径向补偿

## 9. Three Classes of Geometric Invariants

### 9.1 Conformal Invariants

- 由 Mercator 主分支给出
- 对应局部角度结构、局部形状方向、局部高纬敏感性

### 9.2 Area Invariants

- 由 Equal-Area 与 Band-mass 给出
- 对应点级面积坐标一致性与带级离散质量守恒

### 9.3 Radial Invariants

- 由 Equidistant 分支给出
- 对应相对中心的球面传播半径一致性

## 10. Strictness Boundary

严格的部分：

- 一旦 `(lambda, phi)` 被确定，Mercator、Equal-Area、Band-mass 与 Equidistant 分支都严格按地图投影或球面几何不变量构造

非严格的部分：

- `(lambda, phi)` 不是地球上的真实经纬度
- 它是从 hidden trajectory 中诱导出的 latent spherical chart

最准确的表述是：

我们不是证明 hidden 就是地球表面，而是在 latent spherical chart 上严格使用地图投影不变量。

## 11. Originality Statement

Mercator、Lambert Equal-Area、球面大圆距离等公式来源于经典地图投影与球面几何。

本项目的原创性不在于经典公式本身，而在于：

- 将 teacher hidden trajectory 解析为 latent spherical chart
- 在同一潜在坐标上联合使用 Mercator、Equal-Area 与 Azimuthal-Equidistant 三类互补几何约束
- 构造一个 multi-projection compensation chart distillation framework

## 12. Staging Rule

本项目的分期规则如下：

- `V1`：只启用 `Mercator v5` 主线与既有对照组，作为首轮可运行结果线
- `V2`：作为 `Mercator` 方法第二版，在保持相同 anchor mapping、valid-token protocol、trainer plumbing 和 baseline fairness 的前提下，启用 `Equal-Area`、`Band-Mass`、`Equidistant` 三类补偿插件

因此，`MPCCD` 当前在仓库中的角色是：

- 方法定义已冻结
- 作为 `Mercator V2` 的插件化骨架可先行搭建
- 但不应回写成当前 `V1` 已实现结果
