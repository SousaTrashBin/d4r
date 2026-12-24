"""fg/dlssg on native Windows: the T1 kernels for D3D12 (32 KB of shared memory a workgroup) and glsl2hlsl.py's forms.

No NVIDIA code: the T1 sources come from the repository's generators, the snippets are written here."""
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FG = ROOT / 'fg/dlssg'
sys.path.insert(0, str(FG / 'translator'))
import glsl2hlsl  # noqa: E402

LAYERS = ['b0_bot0', 'b0_bot1', 'b0_conv0', 'b0_conv1', 'b0_conv2', 'b1_bot0', 'b1_bot1', 'b1_conv0', 'b1_conv1',
          'b1_conv2', 'convPre']
# the generators read their settings when they are imported: one process per setting
BUILD = '''
import importlib, json, sys
sys.dont_write_bytecode = True
sys.path[:0] = [%r, %r]
print(json.dumps({n: importlib.import_module(n).build('') for n in %r}))
'''


def layers(limit):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('NVX_T1', 'NVXRT', 'PTXC'))}
    env['NVX_T1_ACC'] = 'fast'
    if limit:
        env['NVX_T1_LDS'] = str(limit)
    code = BUILD % (str(FG / 't1'), str(FG / 'translator'), LAYERS)
    return json.loads(subprocess.run([sys.executable, '-c', code], env=env, check=True, capture_output=True, text=True).stdout)


def shared_bytes(glsl):
    return int(re.search(r'uint smem\[(\d+)\]', glsl).group(1)) * 4


class SharedMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vulkan, cls.d3d12 = layers(0), layers(32768)

    def test_every_layer_fits_d3d12(self):
        for name, (glsl, _) in self.d3d12.items():
            self.assertLessEqual(shared_bytes(glsl), 32768, name)

    def test_only_the_layers_that_do_not_fit_change(self):
        changed = {n for n in LAYERS if self.vulkan[n] != self.d3d12[n]}
        self.assertEqual(changed, {n for n in LAYERS if shared_bytes(self.vulkan[n][0]) > 32768})

    def test_the_layers_convert_to_hlsl(self):
        for name, (glsl, _) in self.d3d12.items():
            text, _, _ = glsl2hlsl.convert(glsl)
            self.assertIn('matrixMultiplyAdd(', text, name)

    def test_computed_pointer_offsets_are_listed_for_the_host(self):
        for name in ('b0_bot0', 'b1_bot0'):
            self.assertIn('// pointer parameters: 0 8 32 56 64 72\n', glsl2hlsl.convert(self.d3d12[name][0])[0])


class Forms(unittest.TestCase):
    def test_view_store_with_a_load_in_its_value(self):
        self.assertEqual(glsl2hlsl.rewrite_view('smh[o + 1u] = f(smh[o]) - smh[smh[2u]];', 'smh', 'smh'),
                         'nvx_smh_st(o + 1u, f(nvx_smh_ld(o)) - nvx_smh_ld(nvx_smh_ld(2u)));')

    def test_clustered_operations(self):
        self.assertEqual(glsl2hlsl.clustered_ops('s = subgroupClusteredAdd(vec2(a, g(b)), 16);'),
                         's = nvx_clustered_add16(vec2(a, g(b)));')
        self.assertEqual(glsl2hlsl.clustered_ops('b = subgroupClusteredOr(b, 8u);'), 'b = nvx_clustered_or8(b);')
        with self.assertRaises(glsl2hlsl.Err):
            glsl2hlsl.clustered_ops('subgroupClusteredAdd(x, n)')

    def test_array_constructor_and_file_scope_variables(self):
        self.assertEqual(glsl2hlsl.array_ctors('const uint C[2] = uint[2](4u, f(1u));'), 'const uint C[2] = { 4u, f(1u) };')
        self.assertEqual(glsl2hlsl.static_globals('uint a;\nvoid f() {\n    uint b;\n}'), 'static uint a;\nvoid f() {\n    uint b;\n}')

    def test_unconverted_glsl_is_an_error(self):
        with self.assertRaises(glsl2hlsl.Err):
            glsl2hlsl.convert_body('void main() {\n    x = subgroupShuffleXor(x, 1u);\n}\n')

    def test_wave_size_is_the_hosts(self):
        self.assertIn('[WaveSize(NVX_WAVE)]', glsl2hlsl.ENTRY)


if __name__ == '__main__':
    unittest.main()
