"""Fails on a key written twice in a GitHub workflow. PyYAML keeps the last one silently and GitHub
rejects the whole file, which is how a red CI on 2026-12-17 got past `make ci`."""

from pathlib import Path
import sys

import yaml


class Strict(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(k, deep=deep) for k, _ in node.value]
        twice = {k for k in keys if keys.count(k) > 1}
        if twice:
            raise yaml.constructor.ConstructorError(
                None, None, f"written twice: {twice}", node.start_mark
            )
        return super().construct_mapping(node, deep)


if __name__ == "__main__":
    for f in sorted(Path(".github/workflows").glob("*.yml")):
        try:
            yaml.load(f.read_text(), Strict)
        except yaml.YAMLError as e:
            sys.exit(f"{f}: {e}")
    print("workflows ok")
