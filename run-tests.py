"""
run-tests.py

Runs all unit test suites (API, model, logger) with a single
command:

    python run-tests.py
"""

import unittest
import sys

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.discover("unittests", pattern="*Tests.py"))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    sys.exit(0 if result.wasSuccessful() else 1)
