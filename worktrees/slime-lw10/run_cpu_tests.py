"""Import the real objective without initializing optional CUDA backend plugins."""
import sys,types,os
from pathlib import Path
if __name__=='__main__':
 root=Path(sys.argv.pop(1)).resolve();os.environ['OBJECTIVE_CHUNK_TEST_ROOT']=str(root)
else:
 root=Path(os.environ['OBJECTIVE_CHUNK_TEST_ROOT'])
sys.path[:0]=[str(root),str(root/'tests')]
# Spawned Gloo workers import this module as __mp_main__; keep their import path.
package=types.ModuleType('slime.backends.megatron_utils')
package.__path__=[str(root/'slime/backends/megatron_utils')]
sys.modules[package.__name__]=package
if __name__=='__main__':
 import pytest
 raise SystemExit(pytest.main(sys.argv[1:]))
