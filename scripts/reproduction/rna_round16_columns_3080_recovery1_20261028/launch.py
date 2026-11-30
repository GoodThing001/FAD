"""Independent runner entry for the recording-only recovery."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.reproduction.rna_round16_columns_3080_recovery1_20261028.background_driver import main
if __name__=='__main__':main()
