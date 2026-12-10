"""tests import the plugin package directly: put this repo on sys.path (create_bmk does it on discovery)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
