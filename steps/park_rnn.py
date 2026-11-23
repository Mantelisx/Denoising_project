"""Train the Park and Lee ReLU RNN adaptation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.literature_training import main

if __name__ == "__main__":
    main("park_rnn")
