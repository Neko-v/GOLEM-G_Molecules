# filter_wrappers.py
from examples.molecule_search.mol_adapter import MolAdapter
from .chem_filters import is_chemically_valid


adapter = MolAdapter

def graph_passes_filter(graph) -> bool:
    """
    如果通过了SA/QED的阈值, Return True
    """
    smiles = adapter.restore(graph).get_smiles(aromatic=True)
    return is_chemically_valid(smiles)

