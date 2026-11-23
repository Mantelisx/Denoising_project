"""Generate a text file listing training and validation files for full mode."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.experiment_utils import experiment_splits

training, validation, test = experiment_splits('full')

output = []
output.append('FULL MODE DATASET SPLIT')
output.append('=' * 60)
output.append('')
output.append(f'Total training pairs: {len(training)}')
output.append(f'Total validation pairs: {len(validation)}')
output.append(f'Total test pairs: {len(test)}')
output.append('')
output.append(f'Training speakers: {sorted(set(p.speaker for p in training))}')
output.append(f'Validation speakers: {sorted(set(p.speaker for p in validation))}')
output.append('')
output.append('TRAINING FILES:')
for p in sorted(training, key=lambda x: x.name):
    output.append(f'  {p.name}')
output.append('')
output.append('VALIDATION FILES:')
for p in sorted(validation, key=lambda x: x.name):
    output.append(f'  {p.name}')
output.append('')
output.append('TEST FILES (not used for training or early stopping):')
for p in sorted(test, key=lambda x: x.name)[:10]:
    output.append(f'  {p.name}')
if len(test) > 10:
    output.append(f'  ... and {len(test) - 10} more test files')

text = '\n'.join(output)
print(text)

output_file = Path(__file__).parent.parent / 'steps_output' / 'neural_training' / 'DATASET_SPLIT.txt'
output_file.parent.mkdir(parents=True, exist_ok=True)
output_file.write_text(text, encoding='utf-8')
print(f'\nSaved to: {output_file}')
