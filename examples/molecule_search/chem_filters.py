# chem_filters.py
from rdkit import Chem
from rdkit.Chem import QED
import importlib.util, sys, pathlib


sas_path = pathlib.Path(__file__).resolve().parent / "sascorer.py"
spec = importlib.util.spec_from_file_location("sascorer", sas_path)
sascorer = importlib.util.module_from_spec(spec)
sys.modules["sascorer"] = sascorer
spec.loader.exec_module(sascorer)

def is_chemically_valid(smiles: str,
                        sa_threshold: float = 5.0,
                        qed_threshold: float = 0.3) -> bool:  
                        # 目前阈值设 SA ≤ 6、QED ≥ 0.2 足够宽，只挡掉最差分子。后面可以根据实验结果再收紧
    """
    Returns True if molecule passes basic chemical sanity,
    SA <= sa_threshold, and QED >= qed_threshold.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False

    sa  = sascorer.calculateScore(mol)
    if sa > sa_threshold:
        return False

    qed = QED.qed(mol)
    if qed < qed_threshold:
        return False
    return True