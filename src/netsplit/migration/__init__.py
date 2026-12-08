"""Step 2, mid-request layer migration: when to move layers between two GPUs while a long
answer is generating, across link speeds (cost-aware controller, live link estimate).
Complements netsplit.step2 (between-request repartitioning, policy/detector study)."""
