import glob
from examples.molecule_search.mol_adapter import MolAdapter
from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
from rdkit.Chem import MolToSmiles

adapter = MolAdapter()

# 加载所有history_trial_x.json
history_files = glob.glob("results/**/history_trial_*.json", recursive=True)
all_smiles = set()

for file in history_files:
    history = OptHistory.load(file)
    # final_choices是每个trial最终最优的分子（也可以换成所有archive/种群分子）
    for ind in history.final_choices:
        mol = adapter.restore(ind.graph)
        rdkit_mol = mol.get_rw_molecule()
        smiles = MolToSmiles(rdkit_mol)
        all_smiles.add(smiles)

# 保存为smi文件
with open("golem_generated.smi", "w") as f:
    for smiles in all_smiles:
        f.write(smiles + "\n")

print(f"Exported {len(all_smiles)} unique molecules to golem_generated.smi")