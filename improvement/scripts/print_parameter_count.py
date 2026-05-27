import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from improvement.src.models import SmallMNISTCNN

print(sum(p.numel() for p in SmallMNISTCNN().parameters()))
