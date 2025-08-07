# examples/molecule_search/custom_selection.py
from rdkit import Chem
from rdkit.Chem import QED
from sascorer import calculateScore as sa_score
from golem.core.optimisers.genetic.operators.selection import default_selection_behaviour
from golem.core.optimisers.genetic.operators.operator import PopulationT
from typing import List
from examples.molecule_search.mol_adapter import MolAdapter


@default_selection_behaviour  # 自动带去重、填充等逻辑
def saqed_tournament(individuals: PopulationT, pop_size: int,
                     fraction: float = 0.1) -> PopulationT:
    # Tournament 选择：先筛 SA≤4 与 QED≥0.4, 再比 fitness。

    # 新方案：用连续加权分排序，如同WT版本
    # score = 0.6 * benchmark + 0.2 * SA + 0.2 * QED
    # 其中SA 在 1 - 0之间(由SA=3 至 SA>=7映射)
    from random import sample        # 延迟 import, 兼容 joblib
    import math

    group_size = max(2, math.ceil(len(individuals) * fraction))
    chosen: List = []

    for _ in range(pop_size * 10):
        if len(chosen) >= pop_size:
            break
        group = sample(individuals, min(group_size, len(individuals)))

        # 连续加权排序键
        def key(ind):
            # smi = MolAdapter().restore(ind.graph).get_smiles(aromatic=True)
            # sa  = sa_score(Chem.MolFromSmiles(smi))
            # sa_scaled = max(0.0, 1-(sa-3)/4)  # 3 -> 1, 7 -> 0
            # qed = QED.qed(Chem.MolFromSmiles(smi))
            # sa_flag  = 1 if sa  <= 4   else 0  # 选择算子SAQED Tournament, 在经过HF硬过滤is_chemically_valid()之后，在合格里再次提高标准
            # qed_flag = 1 if qed >= 0.4 else 0  # 弃用，因为GuacaMol分数掉太多，需要软排序
            # return (sa_flag, qed_flag, ind.fitness.value)

            # benchmark = -ind.fitness.value  # 已经是0-1, 越大越好
            # composite = 0.6 * benchmark + 0.2 * sa_scaled + 0.2 * qed  # 越大越优
            # return composite
            return -sum(ind.fitness.values)


        best = max(group, key=key)
        individuals.remove(best)
        chosen.append(best)
    return chosen