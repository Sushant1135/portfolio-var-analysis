"""Generate the SYNTHETIC sample dataset (data/sample_data/synthetic_daily_returns.csv).

The returns are simulated, not market data: correlated Student-t shocks with GARCH-style volatility clustering.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.portfolio import generate_synthetic_returns  # noqa: E402

out = Path(__file__).resolve().parents[1] / "data" / "sample_data" / "synthetic_daily_returns.csv"
df = generate_synthetic_returns(assets=("EQUITY", "BOND", "GOLD"), n_obs=1500, seed=42)
df.round(6).to_csv(out)
print("wrote", out, df.shape)
