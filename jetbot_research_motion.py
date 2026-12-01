"""Short simulator-only regression for the updated low-height guard."""
from jetbot.experiments.research_run import main

if __name__ == "__main__":
    main(static_enabled=False, motion_subset=("open", "low_surface", "stale_depth"))
