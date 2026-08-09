# Root conftest so a fresh, uninstalled clone can run plain `pytest`:
# pytest prepends this directory to sys.path, letting `import diffthg`
# resolve in place (flat layout).
