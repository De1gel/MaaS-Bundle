# 一般供给成本接口

`BundleDesignProblem` 接受 `provision_cost`，表示每位订阅者的供给成本
\(K_b(\varepsilon_b)\)。允许套餐特定、非线性、非凸、非单调函数，以及同一套餐内
不同模式额度之间的交叉项。每个套餐的成本只能依赖该套餐自身的额度。

## 使用方式

```python
import numpy as np
from maas_bundle import BundleDesignProblem, CallableProvisionCost

# 输入只含订阅套餐，不含 PAYG；e.shape == (B, M)。
cost = CallableProvisionCost(
    mode_count=2,
    value=lambda e: 0.1 * e.sum(axis=1) + 0.02 * (e.sum(axis=1)) ** 2,
    gradient=lambda e: np.broadcast_to(
        0.1 + 0.04 * e.sum(axis=1, keepdims=True), e.shape
    ),
    curvature="convex",
    nondecreasing=True,
)
problem = BundleDesignProblem(
    traveler_weights=weights,
    provision_cost=cost,
    route_oracles=oracles,
    demand_distributions=distributions,
)
```

`value` 返回 `(B,)`，`gradient` 返回 `(B, M)`。行顺序始终对应套餐 `1..B`，
因此可用按行系数表达不同套餐的成本。回调必须确定性计算且不能修改输入；算法传入
只读额度数组。模型参数在一次求解期间应保持不变。也可直接实现公共 `ProvisionCost`
协议的 `mode_count`、`values(e)` 和 `gradients(e)`，接入自动微分或其他计算后端。

省略 `gradient` 时，`CallableProvisionCost` 使用三点数值差分；在零额度附近使用
前向差分，避免评估负额度。建议能提供解析梯度时显式提供。

旧写法 `BundleDesignProblem(..., unit_allowance_cost=k)` 继续可用，内部转换为
`LinearProvisionCost(k)`；它与 `provision_cost` 二选一。已有问题也可通过
`dataclasses.replace(problem, provision_cost=cost)` 更换成本模型。
兼容属性 `problem.unit_allowance_cost` 在线性模型下返回只读系数，一般模型下返回
`None`。新代码统一使用 `problem.provision_cost`。

## 数学约定与求解范围

与论文一致，成本非负、连续，满足 \(K_b(0)=0\)，并在使用导数的位置连续可微。
初始化检查零额度成本；每次计算检查值/梯度的形状及有限性，并检查成本非负。
连续性、光滑性和套餐间独立性由成本模型提供者保证，运行时不作全域验证。
PAYG 不交给成本回调，成本和 margin 固定为零。

利润、optimistic margin tie-break、正利润初值筛选、区域 NLP 与 incumbent 验收
统一使用这个接口。区域目标及其梯度为

\[
\Pi_\alpha=\sum_bD_b(C_b-K_b(\varepsilon_b)),\qquad
\partial_{C_b}\Pi_\alpha=D_b,\qquad
\nabla_{\varepsilon_b}\Pi_\alpha=-D_b\nabla K_b.
\]

接口不限定函数形状，但当前 SLSQP / `trust-constr` 是局部 NLP 求解器。
不可微折点、阶跃或不连续函数需要相应的求解方式；提供数值差分并不能自动得到
这些情况下的收敛保证。非凸成本也不保证全局最优。

### HiGHS 区域分支定界

见 `scripts/refine-regional-global-bounds.py`。该脚本搜索给定分配的两个订阅套餐，
价格收入仍为 $D_bC_b$。固定配额后沿用原定价步骤，并用真实成本计算可行利润。
节点 LP 和利润门槛使用成本下界，以保持利润上界的方向。

- `LinearProvisionCost` 沿用线性目标和线性预算截角。
- `curvature="convex"` 配合显式提供的解析梯度或有效次梯度，用成本的支撑面
  形成节点 LP。预算截角使用一条成本支撑面，根节点还可用辅助 LP 限制总成本。
  若省略 `CallableProvisionCost` 的梯度，则使用一般成本下界。
- `curvature="concave"` 用各配额顶点的成本值和已有的凸组合权重形成成本下界。
  截角平面在全部盒角都低于真实成本，因此由凹性可知它在整个盒内有效。
- `curvature="general"` 可提供 `box_lower_bound(lo, hi)`，返回每个套餐在整个盒内
  有效的每位订阅者成本下界。也可以提供 `box_affine_lower_bound(lo, hi)`，返回
  截距 `(B,)` 和斜率 `(B, M)`，用于节点 LP 和预算截角。未提供这些下界时，
  若已声明 `nondecreasing=True`，使用盒子下角的成本。其余情形使用零成本下界，
  这仍是有效松弛，差距可能无法闭合。

形状声明和盒上成本下界由模型提供者保证。若提供有限的 `allowance_upper_bounds`，
搜索覆盖该域。若成本分量单调不减且路线估值有有限饱和点，可由饱和点建立有限域，
因为截掉饱和点以上的配额不会改变相关选择约束，并且供给成本不会上升。

可用 `--cost-case linear|convex|concave|nonconvex` 重放已经保存的 Sioux Falls
区域。非线性场景重新运行 SLSQP 约束生成来初始化下界，并用全量选择约束复核菜单。
各场景的利润和上界分别计算。

## 性能与验证

成本按套餐批量计算，不按旅客重复计算；同一菜单的区域利润/梯度缓存复用，
仅计算目标时不触发路径估值。路径 oracle、choice constraints 和 full separation
保持原有形式。`trust-constr` 对线性成本保留零目标 Hessian；一般成本采用 BFGS
曲率近似，SLSQP 使用其原有拟牛顿机制。

接口本身不增加变量或选择约束数量，但总耗时仍取决于成本求值、导数和目标曲率。
未提供梯度时，每次梯度约需 `2*M` 次额外成本求值，在边界还需要基准值。
不能由“交给求解器”推出性能一定不变。

`tests/design/test_cost.py` 覆盖线性兼容、套餐特定 tie-break、跨模式差分、
非凸非单调成本、初值筛选和利润验收，以及两种求解器的非线性解析最优解检查：
在选择约束给出 \(C\le\varepsilon\) 的实例中，令 \(K=\varepsilon^2\)，
验证最优 \(C=\varepsilon=1/2\)、利润 \(1/4\)。现有 two-route / Sioux Falls
默认实验参数仍采用共享线性成本，不能当作一般非线性成本的规模实验。
