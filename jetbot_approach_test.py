"""Explicit two-target physics regression. Runs both trials and exits."""
from jetbot.experiments.approach_test import main

if __name__ == '__main__':
    main(auto_targets=('box', 'cylinder'))
