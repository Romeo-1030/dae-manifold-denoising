"""Print or run a historical training configuration in a separate output directory."""

import argparse
import ast
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def command(experiment, download):
    index = json.loads((ROOT / "configs/index.json").read_text())
    trainer = Path("src") / index[experiment]["trainer"]
    config = json.loads((ROOT / "configs" / f"{experiment}.json").read_text())
    tree = ast.parse((ROOT / trainer).read_text())
    options = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument" and isinstance(node.args[0], ast.Constant)):
            name = node.args[0].value
            if name.startswith("--"):
                action = next((ast.literal_eval(k.value) for k in node.keywords
                               if k.arg == "action"), None)
                options[name[2:]] = action
    output = Path("training-output") / experiment
    config.update(out_dir=str(output), resume=False, download=download)
    argv = [sys.executable, str(trainer)]
    for name, action in options.items():
        if name not in config:
            continue
        value = config[name]
        if action == "store_true":
            if value:
                argv.append(f"--{name}")
        elif action == "store_false":
            if not value:
                argv.append(f"--{name}")
        else:
            argv.extend([f"--{name}", str(value)])
    return argv, output


def main():
    index = json.loads((ROOT / "configs/index.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=sorted(index))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    argv, output = command(args.experiment, args.download)
    print(shlex.join(["python", *argv[1:]]), flush=True)
    if args.execute:
        (ROOT / output).mkdir(parents=True, exist_ok=False)
        subprocess.run(argv, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
