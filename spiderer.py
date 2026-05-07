"""Module principal de Spiderer."""

import sys
import os

# Ajouter le chemin des modules au path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'modules'))

from modules.spiderer import main

if __name__ == "__main__":
    main()
