"""Validate all production stages in both precision variants."""
import re
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
directory = Path(sys.argv[1])
stages = sorted(src.stem for src in root.glob('frame_*.frag'))
if len(stages) != 10:
    raise SystemExit('unexpected set of fragment stages')
for stage in stages:
    for suffix in ('', '_mixed'):
        module = directory / (stage+suffix+'.spv')
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', module], check=True)
        text = subprocess.check_output(['spirv-dis', '--raw-id', module], text=True)
        constants = set(re.findall(r'(%\d+) = OpConstant\s', text))
        for line in text.splitlines():
            if re.search(r'Op(?:Type(?:Runtime)?Array|Vector(?:Extract|Insert)Dynamic)\b', line):
                raise SystemExit(f'{module}: {line}')
            if re.search(r'Op(?:InBounds)?(?:Ptr)?AccessChain\b', line):
                if not set(re.findall(r'%\d+', line)[3:]) <= constants:
                    raise SystemExit(f'{module}: nonconstant index: {line}')
        print(module.name, 'validated, no arrays or dynamic indices')
print(len(stages)*2, 'production fragment modules passed')
