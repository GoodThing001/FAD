"""Experiment-runner entry for the bounded five-arm pool study."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.reproduction.bo_pool_refresh_20261028.driver import main
if __name__=='__main__':main()
